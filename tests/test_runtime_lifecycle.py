"""Regression tests for inference services across independent application lifetimes."""

from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from starlette.requests import Request

from bodyup_cloud.app import dependencies, main
from bodyup_cloud.config.settings import settings


async def test_services_do_not_outlive_their_configured_app(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "project_root", tmp_path)
    monkeypatch.setattr(settings, "model_path", "none.pkl")
    monkeypatch.setattr(settings, "ed25519_private_key_path", "keys/private.pem")
    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(settings, "openai_api_key", "local-placeholder")
    monkeypatch.setattr(main, "init_db", AsyncMock())
    monkeypatch.setattr(main, "_seed_admin", AsyncMock())
    a, b = FastAPI(), FastAPI()
    with patch.object(dependencies, "create_provider") as create_provider:
        async with main.lifespan(a) as state_a:
            req_a = Request({"type": "http", "app": a, "state": state_a})
            model_a = dependencies.get_model_registry(req_a)
            assert dependencies.get_prescription_generator(req_a).llm is create_provider.return_value
            assert dependencies.get_signer(req_a) is not None
            monkeypatch.setattr(settings, "openai_api_key", "")
            async with main.lifespan(b) as state_b:
                req_b = Request({"type": "http", "app": b, "state": state_b})
                assert dependencies.get_prescription_generator(req_b) is None
                assert dependencies.get_model_registry(req_b) is not model_a
                assert dependencies.get_model_registry(req_a) is model_a
                assert dependencies.get_signer(req_b) is not dependencies.get_signer(req_a)
    req_off = Request({"type": "http", "app": b})
    assert dependencies.get_model_registry(req_off) is dependencies.get_model_registry(req_off)
    assert dependencies.get_signer(req_off) is None


def test_startup_from_separate_working_directory(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    project = tmp_path / "assets"
    working = tmp_path / "working"
    working.mkdir()
    env = {
        **os.environ,
        "PYTHONPATH": str(root),
        "PROJECT_ROOT": str(project),
        "ENVIRONMENT": "development",
        "DATABASE_URL": "sqlite+aiosqlite:///state/bodyup.db",
        "ED25519_PRIVATE_KEY_PATH": "keys/test.pem",
        "MODEL_PATH": "absent.pkl",
        "LLM_PROVIDER": "unconfigured",
        "ADMIN_EMAIL": "",
        "ADMIN_PASSWORD": "",
    }
    # Run the normal startup in its own process so its DB engine, logging config,
    # local keys and environment cannot affect another test or installation.
    code = """
from fastapi.testclient import TestClient
from bodyup_cloud.app.main import app
with TestClient(app) as client:
    assert client.get('/health').status_code == 200
    assert client.get('/admin/login').status_code == 200
"""
    subprocess.run([sys.executable, "-c", code], cwd=working, env=env, check=True)
    assert (working / "state/bodyup.db").is_file()
    assert not (project / "state").exists()
    assert (project / "keys/test.pem").is_file()
