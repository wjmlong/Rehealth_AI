import logging
from fastapi import Request

from bodyup_cloud.config.settings import settings
from bodyup_cloud.engine.risk_scorer import ModelRegistry
from bodyup_cloud.engine.llm_provider import create_provider
from bodyup_cloud.engine.prescription_generator import PrescriptionGenerator
from bodyup_cloud.engine.report_signer import ReportSigner

logger = logging.getLogger(__name__)

def load_model_registry() -> ModelRegistry:
    registry = ModelRegistry()
    model_path = settings.project_root / settings.model_path
    if model_path.exists():
        registry.register("default", str(model_path))
        logger.info("Loaded risk model from %s", model_path)
    else:
        logger.warning("Risk model not found at %s — /inference/score will be unavailable", model_path)
    return registry


def load_prescription_generator() -> PrescriptionGenerator | None:
    api_keys = {
        "claude": settings.anthropic_api_key,
        "openai": settings.openai_api_key,
        "openrouter": settings.openrouter_api_key,
        "mimo": settings.mimo_api_key,
    }
    api_key = api_keys.get(settings.llm_provider, "")
    if not api_key:
        logger.warning("No LLM API key for provider '%s' — prescription generation unavailable", settings.llm_provider)
        return None
    extra = {"base_url": settings.mimo_base_url} if settings.llm_provider == "mimo" else {}
    provider = create_provider(settings.llm_provider, api_key, settings.llm_model, **extra)
    logger.info("LLM provider initialized: %s (%s)", settings.llm_provider, settings.llm_model)
    return PrescriptionGenerator(provider)


def load_signer() -> ReportSigner | None:
    key_path = settings.project_root / settings.ed25519_private_key_path
    if not key_path.exists():
        logger.warning("Ed25519 key not found at %s — report signing unavailable", key_path)
        return None
    from cryptography.hazmat.primitives.serialization import load_pem_private_key
    private_key = load_pem_private_key(key_path.read_bytes(), password=None)
    logger.info("Ed25519 signer initialized from %s", key_path)
    return ReportSigner(private_key)


def get_model_registry(request: Request) -> ModelRegistry:
    if hasattr(request.state, "model_registry"):
        return request.state.model_registry
    # ASGI servers can disable lifespan. Retain lazy loading on that app.
    if not hasattr(request.app.state, "model_registry"):
        request.app.state.model_registry = load_model_registry()
    return request.app.state.model_registry


def get_prescription_generator(request: Request) -> PrescriptionGenerator | None:
    return getattr(request.state, "prescription_generator", None)


def get_signer(request: Request) -> ReportSigner | None:
    return getattr(request.state, "signer", None)
