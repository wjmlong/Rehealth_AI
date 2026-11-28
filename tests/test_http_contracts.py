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


@pytest.mark.parametrize("token", ["unusable", create_access_token({"sub": "unknown"}), create_access_token({})])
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
