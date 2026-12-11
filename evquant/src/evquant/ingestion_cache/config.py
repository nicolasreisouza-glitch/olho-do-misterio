"""Configuração de ingestão validada (pydantic v2) a partir de um mapeamento ou de YAML.

Nenhum limite de plano gratuito é assumido: cada fonte tem de declarar ``bucket`` e ``quota``.
Ver ``config/ingestion.example.yaml`` para um exemplo comentado.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from evquant.core_contracts.errors import ConfigurationError
from evquant.ingestion_cache.breaker_policy import BreakerConfig
from evquant.ingestion_cache.quota import QuotaConfig
from evquant.ingestion_cache.rate_limiter import BucketConfig
from evquant.ingestion_cache.ttl_policy import TtlConfig

SourceId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9_]+$")]


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SourceSettings(_Strict):
    source_id: SourceId
    priority: Annotated[int, Field(ge=0)]
    bucket: BucketConfig
    quota: QuotaConfig
    breaker: BreakerConfig = BreakerConfig()


class IngestionSettings(_Strict):
    sources: tuple[SourceSettings, ...]
    ttl: TtlConfig = TtlConfig()
    timeout_s: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 20.0

    @model_validator(mode="after")
    def _unique(self) -> IngestionSettings:
        ids = [s.source_id for s in self.sources]
        if len(set(ids)) != len(ids):
            raise ValueError(f"source_id repetido: {ids}")
        return self

    def source(self, source_id: str) -> SourceSettings:
        for item in self.sources:
            if item.source_id == source_id:
                return item
        raise ConfigurationError(f"fonte não configurada: {source_id!r}")

    def buckets(self) -> dict[str, BucketConfig]:
        return {s.source_id: s.bucket for s in self.sources}

    def quotas(self) -> dict[str, QuotaConfig]:
        return {s.source_id: s.quota for s in self.sources}

    def breakers(self) -> dict[str, BreakerConfig]:
        return {s.source_id: s.breaker for s in self.sources}

    def priorities(self) -> dict[str, int]:
        return {s.source_id: s.priority for s in self.sources}


def load_ingestion_settings(data: Mapping[str, object]) -> IngestionSettings:
    return IngestionSettings.model_validate(data)


def load_ingestion_settings_yaml(text: str) -> IngestionSettings:
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ConfigurationError("o YAML de ingestão tem de ser um mapeamento na raiz")
    return load_ingestion_settings(data)
