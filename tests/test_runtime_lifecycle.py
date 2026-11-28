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
