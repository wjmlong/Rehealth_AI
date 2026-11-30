import httpx
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from bodyup_cloud.app.auth import COOKIE_NAME, create_access_token
from bodyup_cloud.app.main import app
from bodyup_cloud.db.database import Base, get_db
from bodyup_cloud.db.models import User


@pytest_asyncio.fixture
async def sessions():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def client(sessions):
    async def test_db():
        async with sessions.begin() as session:
            yield session

    app.dependency_overrides[get_db] = test_db
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as http:
            yield http
    finally:
        del app.dependency_overrides[get_db]


def account(role):
    return {"email": f"{role}@example.org", "password": "test-only-pass", "full_name": role, "role": role}


def bearer(user_id):
    return {"Authorization": "Bearer " + create_access_token({"sub": str(user_id)})}


async def test_registration_and_transport_contracts(client, sessions):
    schema = (await client.get("/openapi.json")).json()["paths"]
    registration = schema["/auth/register"]["post"]
    assert registration["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith("/UserCreate")
    assert {} in registration["security"]
    assert (await client.get("/health")).json()["status"] == "ok"
    patient = await client.post("/auth/register", json=account("patient"))
    assert patient.status_code == 201
    assert patient.json()["role"] == "patient"
    protected = await client.get("/auth/me")
    assert protected.status_code == 401
    assert protected.headers["WWW-Authenticate"] == "Bearer"
    login = await client.post("/auth/login", data={
        "username": account("patient")["email"], "password": account("patient")["password"],
    })
    assert login.status_code == 200
    token = login.json()["access_token"]
    credentials = {"Authorization": f"Bearer {token}"}
    assert (await client.get("/auth/me", headers=credentials)).json()["id"] == patient.json()["id"]
    assert (await client.post("/auth/register", json=account("doctor"))).status_code == 401
    forbidden = await client.post("/auth/register", json=account("doctor"), headers=credentials)
    assert forbidden.status_code == 403

    async with sessions.begin() as session:
        admin = User(email="admin@example.org", role="admin", full_name="Admin", hashed_password="unused")
        session.add(admin)
        await session.flush()
        admin_id = admin.id
    created = await client.post("/auth/register", json=account("doctor"), headers=bearer(admin_id))
    assert created.status_code == 201
    assert created.json()["role"] == "doctor"
    admin_token = create_access_token({"sub": str(admin_id)})
    client.cookies.set(COOKIE_NAME, admin_token)
    assert (await client.get("/admin/api/users")).status_code == 200
    client.cookies.set(COOKIE_NAME, token)
    denied = await client.get("/admin/api/users")
    assert (denied.status_code, denied.headers["location"]) == (303, "/admin/login")

    async with sessions.begin() as session:
        admin = await session.get(User, admin_id)
        admin.is_active = False
    assert (await client.get("/auth/me", headers=bearer(admin_id))).status_code == 401
    client.cookies.set(COOKIE_NAME, admin_token)
    assert (await client.get("/admin/api/users")).status_code == 303


@pytest.mark.parametrize("token", [
    "unusable", create_access_token({"sub": "unknown"}), create_access_token({}),
    create_access_token({"sub": str(2**63)}),
])
async def test_unresolvable_credentials_follow_transport_contract(client, token):
    response = await client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    client.cookies.set(COOKIE_NAME, token)
    redirect = await client.get("/admin/api/users")
    assert (redirect.status_code, redirect.headers["location"]) == (303, "/admin/login")


async def test_admin_pages_and_login_errors_render(client, sessions):
    from bodyup_cloud.app.auth import hash_password

    login_page = await client.get("/admin/login")
    assert login_page.status_code == 200
    assert "text/html" in login_page.headers["content-type"]
    denied = await client.post("/admin/login", data={"email": "missing@example.org", "password": "sample"})
    assert denied.status_code == 401
    async with sessions.begin() as session:
        for role in ("admin", "patient"):
            session.add(User(email=f"{role}@example.org", full_name=role, role=role,
                             hashed_password=hash_password("sample")))
    denied = await client.post("/admin/login", data={"email": "patient@example.org", "password": "sample"})
    assert denied.status_code == 403
    accepted = await client.post("/admin/login", data={"email": "admin@example.org", "password": "sample"})
    assert accepted.status_code == 303
    assert COOKIE_NAME in accepted.cookies
    for path in ("/admin/", "/admin/users", "/admin/llm", "/admin/models"):
        page = await client.get(path)
        assert page.status_code == 200
        assert "text/html" in page.headers["content-type"]
    assert (await client.get("/static/style.css")).status_code == 200


async def test_patient_history_filters_order_limits_and_response_shape(client, sessions):
    from datetime import datetime, timedelta
    from bodyup_cloud.db.models import MedicalRecord, Notification

    start = datetime(2025, 1, 1)
    async with sessions.begin() as session:
        for user_id in (1, 2):
            session.add(User(id=user_id, email=f"p{user_id}@example.org", role="patient",
                             full_name="Sample", hashed_password="unused"))
        for day in range(52):
            when = start + timedelta(days=day)
            session.add(MedicalRecord(patient_id=1, record_type="checkup", content=str(day),
                                      source="device", created_at=when))
            session.add(Notification(to_user_id=1, type="push" if day % 2 == 0 else "alert",
                                     title=str(day), content="sample", created_at=when))
        session.add(MedicalRecord(patient_id=2, record_type="checkup", content="other", source="device"))
        session.add(Notification(to_user_id=2, type="push", title="other", content="sample"))
    records = (await client.get("/patient/me/records", headers=bearer(1))).json()
    assert [row["content"] for row in records] == [str(day) for day in range(51, 1, -1)]
    assert set(records[0]) == {"id", "record_type", "content", "source", "created_at"}
    prescriptions = (await client.get("/patient/me/prescription", headers=bearer(1))).json()
    assert [row["title"] for row in prescriptions] == ["50", "48", "46", "44", "42"]
    assert set(prescriptions[0]) == {"id", "title", "content", "created_at"}
    recent = (await client.get("/patient/me/notifications?limit=2", headers=bearer(1))).json()
    assert [row["type"] for row in recent] == ["alert", "push"]


async def test_readiness_counts_the_bounded_cohort_without_loading_payloads(client, sessions):
    from sqlalchemy import event, insert
    from bodyup_cloud.db.models import DesensitizedUpload

    async with sessions.begin() as session:
        session.add(User(id=1, email="doctor@example.org", full_name="Doctor", role="doctor",
                         hashed_password="unused"))
        await session.execute(insert(DesensitizedUpload), [{"device_id": "sample", "payload": "{}"}] * 10001)
        engine = session.bind.sync_engine

    statements = []
    def record_statement(conn, cursor, statement, parameters, context, executemany):
        if "desensitized_uploads" in statement:
            statements.append(statement.lower())

    event.listen(engine, "before_cursor_execute", record_statement)
    try:
        response = await client.get("/attribution/group/readiness", headers=bearer(1))
    finally:
        event.remove(engine, "before_cursor_execute", record_statement)
    assert response.json() == {
        "total_uploads": 10000, "min_required": 30, "ideal": 100, "ready": True, "disease_type": "CVD",
    }
    assert statements and all("payload" not in sql for sql in statements)
