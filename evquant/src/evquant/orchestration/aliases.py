"""Aliases do orquestrador (puro): completar a tabela a partir da configuração e listar nomes
de equipas por mapear.

* Competições e casas vêm da configuração do orquestrador (a liga diz o seu ``sport`` da The Odds
  API, a divisão do Football-Data e o id da API-Football): são acrescentadas à tabela se faltarem;
  um alias que já aponte para outro id é conflito (erro de configuração, nunca se escolhe).
* Equipas sem alias numa fonte "provisória" (a The Odds API) recebem um id provisório
  ``toa.<slug>`` — exato e com espaço de nomes próprio, nunca uma correspondência aproximada a um
  id canónico. Esses jogos entram no feed só com o mercado (o modelo não tem histórico dessas
  equipas: ``INSUFFICIENT_HISTORY``/``MODEL_MISSING``) até o alias real ser escrito na tabela.
* :func:`missing_team_aliases` lista os nomes por mapear com uma *sugestão* (id canónico cujo
  sufixo é igual ao slug do nome, ou o mesmo nome já mapeado noutra fonte) para o utilizador
  confirmar e colar no YAML.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import yaml
from pydantic import ValidationError

from evquant.core_contracts.errors import ConfigurationError
from evquant.core_contracts.schemas import SourceFixtureRecord
from evquant.ingestion_cache.adapters.api_football import SOURCE_ID as API_FOOTBALL
from evquant.ingestion_cache.adapters.football_data_csv import SOURCE_ID as FOOTBALL_DATA
from evquant.ingestion_cache.adapters.the_odds_api import SOURCE_ID as THE_ODDS_API
from evquant.normalization_alignment.canonical_ids import (
    AliasConfig,
    AliasTable,
    EntityKind,
    normalize_alias,
)

PROVISIONAL_PREFIX: Final = {THE_ODDS_API: "toa."}
_NON_ALNUM: Final = re.compile(r"[^a-z0-9]+")


def slug(text: str) -> str:
    """``"Bayern München"`` → ``"bayern_munchen"`` (ASCII, minúsculas, ``_``)."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    out = _NON_ALNUM.sub("_", ascii_only.casefold()).strip("_")
    if not out:
        raise ConfigurationError(f"nome sem caracteres utilizáveis: {text!r}")
    return out


def load_alias_config(text: str) -> AliasConfig:
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ConfigurationError("YAML de aliases: esperado um mapeamento na raiz")
    try:
        return AliasConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigurationError(f"tabela de aliases inválida: {exc}") from None


@dataclass(frozen=True, slots=True)
class AliasNeeds:
    """O que a configuração exige na tabela: ``(tipo, fonte, alias) → id``."""

    entries: tuple[tuple[EntityKind, str, str, str], ...]


def config_needs(
    leagues: Iterable[tuple[str, str | None, str | None, int | None]],
    *,
    odds_books: Sequence[str],
    football_data_books: Sequence[str],
) -> AliasNeeds:
    """``leagues`` = ``(competition_id, sport da The Odds API, divisão FD, liga API-Football)``."""
    entries: list[tuple[EntityKind, str, str, str]] = []
    for competition, sport, division, league_id in leagues:
        if sport is not None:
            entries.append((EntityKind.COMPETITION, THE_ODDS_API, sport, competition))
        if division is not None:
            entries.append((EntityKind.COMPETITION, FOOTBALL_DATA, division, competition))
        if league_id is not None:
            entries.append((EntityKind.COMPETITION, API_FOOTBALL, str(league_id), competition))
    entries.extend((EntityKind.BOOK, THE_ODDS_API, book, book) for book in odds_books)
    entries.extend((EntityKind.BOOK, FOOTBALL_DATA, book, book) for book in football_data_books)
    return AliasNeeds(tuple(entries))


def _sections(config: AliasConfig) -> dict[EntityKind, dict[str, dict[str, list[str]]]]:
    return {
        kind: {
            cid: {src: list(a) for src, a in by.items()} for cid, by in config.section(kind).items()
        }
        for kind in EntityKind
    }


def _add(
    sections: dict[EntityKind, dict[str, dict[str, list[str]]]],
    kind: EntityKind,
    source: str,
    alias: str,
    canonical: str,
) -> None:
    sections[kind].setdefault(canonical, {}).setdefault(source, []).append(alias)


@dataclass(frozen=True, slots=True)
class AugmentedAliases:
    table: AliasTable
    provisional: Mapping[str, str]  # alias da fonte → id provisório


def augment_aliases(
    config: AliasConfig,
    needs: AliasNeeds,
    fixtures: Sequence[SourceFixtureRecord],
    *,
    provisional_teams: bool,
) -> AugmentedAliases:
    """Tabela completa: base + necessidades da configuração + equipas provisórias."""
    base = AliasTable.from_config(config)
    sections = _sections(config)
    for kind, source, alias, canonical in needs.entries:
        found = base.lookup(kind, source, alias)
        if found is None:
            _add(sections, kind, source, alias, canonical)
            base = AliasTable.from_config(
                AliasConfig(
                    version=config.version,
                    competitions=sections[EntityKind.COMPETITION],
                    teams=sections[EntityKind.TEAM],
                    books=sections[EntityKind.BOOK],
                )
            )
        elif found != canonical:
            raise ConfigurationError(
                f"{kind.value} {source}:{alias!r} já aponta para {found!r}, "
                f"a configuração do orquestrador diz {canonical!r}"
            )
    provisional: dict[str, str] = {}
    if provisional_teams:
        used_ids = set(sections[EntityKind.TEAM])
        pending: dict[tuple[str, str], str] = {}
        for record in fixtures:
            prefix = PROVISIONAL_PREFIX.get(record.source)
            if prefix is None:
                continue
            for alias in (record.home_alias, record.away_alias):
                if base.lookup(EntityKind.TEAM, record.source, alias) is None:
                    pending.setdefault((record.source, normalize_alias(alias)), alias)
        for (source, _), alias in sorted(pending.items()):
            stem = PROVISIONAL_PREFIX[source] + slug(alias)
            candidate, n = stem, 2
            while candidate in used_ids:
                candidate, n = f"{stem}_{n}", n + 1
            used_ids.add(candidate)
            _add(sections, EntityKind.TEAM, source, alias, candidate)
            provisional[alias] = candidate
    version = config.version + (f"+provisorio{len(provisional)}" if provisional else "")
    table = AliasTable.from_config(
        AliasConfig(
            version=version,
            competitions=sections[EntityKind.COMPETITION],
            teams=sections[EntityKind.TEAM],
            books=sections[EntityKind.BOOK],
        )
    )
    return AugmentedAliases(table=table, provisional=provisional)


@dataclass(frozen=True, slots=True)
class MissingAlias:
    source: str
    competition_alias: str
    alias: str
    suggestion: str | None
    candidates: tuple[str, ...]


def missing_team_aliases(
    config: AliasConfig, fixtures: Sequence[SourceFixtureRecord]
) -> tuple[MissingAlias, ...]:
    """Nomes de equipas sem alias, por fonte e competição, com sugestão única se existir."""
    table = AliasTable.from_config(config)
    teams = config.section(EntityKind.TEAM)
    by_suffix: dict[str, list[str]] = {}
    for canonical in teams:
        by_suffix.setdefault(canonical.rsplit(".", 1)[-1], []).append(canonical)
    by_alias: dict[str, set[str]] = {}
    for canonical, by_source in teams.items():
        for aliases in by_source.values():
            for alias in aliases:
                by_alias.setdefault(normalize_alias(alias), set()).add(canonical)
    seen: dict[tuple[str, str], MissingAlias] = {}
    for record in fixtures:
        for alias in (record.home_alias, record.away_alias):
            if table.lookup(EntityKind.TEAM, record.source, alias) is not None:
                continue
            key = (record.source, normalize_alias(alias))
            if key in seen:
                continue
            candidates = set(by_suffix.get(slug(alias), ())) | by_alias.get(key[1], set())
            ordered = tuple(sorted(candidates))
            seen[key] = MissingAlias(
                source=record.source,
                competition_alias=record.competition_alias,
                alias=alias,
                suggestion=ordered[0] if len(ordered) == 1 else None,
                candidates=ordered,
            )
    return tuple(sorted(seen.values(), key=lambda m: (m.source, m.competition_alias, m.alias)))


def missing_aliases_yaml(missing: Sequence[MissingAlias]) -> str:
    """Excerto ``teams:`` pronto a rever e colar (só as sugestões únicas)."""
    grouped: dict[str, dict[str, list[str]]] = {}
    for item in missing:
        if item.suggestion is None:
            continue
        grouped.setdefault(item.suggestion, {}).setdefault(item.source, []).append(item.alias)
    if not grouped:
        return ""
    return yaml.safe_dump({"teams": grouped}, allow_unicode=True, sort_keys=True)


def apply_suggestions(config: AliasConfig, missing: Sequence[MissingAlias]) -> AliasConfig:
    """Tabela base + as sugestões únicas (para gravar num ficheiro novo e rever antes de usar)."""
    sections = _sections(config)
    for item in missing:
        if item.suggestion is not None:
            _add(sections, EntityKind.TEAM, item.source, item.alias, item.suggestion)
    out = AliasConfig(
        version=config.version + "+sugestoes",
        competitions=sections[EntityKind.COMPETITION],
        teams=sections[EntityKind.TEAM],
        books=sections[EntityKind.BOOK],
    )
    AliasTable.from_config(out)  # colisões levantam aqui, antes de gravar
    return out
