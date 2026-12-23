"""What an older Skryb saved, rewritten to what this one reads: at the start, and in settings that are imported."""

import logging
from collections.abc import Callable

from skryb.core.config import ConfigurationStore
from skryb.hotkeys.bindings import migrate_legacy_hotkey
from skryb.output.output_mode import OutputMode
from skryb.recording.preferences import fold_paper_colourway
from skryb.transcription.model_info import DEFAULT_MODEL, migrate_engine_field, migrate_removed_models
from skryb.transcription.qwen3_asr_prompt import LANGUAGE_NAMES

_logger = logging.getLogger(__name__)


def bring_up_to_date(
    config: ConfigurationStore, crisperwhisper_replacement: Callable[[], str] = lambda: DEFAULT_MODEL,
) -> None:
    """Run every migration below and those of the model and its engine; each saves what it changes."""
    migrate_removed_models(config, crisperwhisper_replacement)
    migrate_engine_field(config)
    migrate_output_mode(config)
    migrate_language(config)
    migrate_stale_batch_block(config)
    migrate_hotkey_bindings(config)
    migrate_paper_colourway(config)


def migrate_output_mode(config: ConfigurationStore) -> None:
    """Rewrite a legacy or unknown ``output.mode`` config value in place.

    Delegates to :meth:`OutputMode.migrate` for the string-to-enum
    mapping and only touches the config when the canonical form
    differs from what was stored.
    """
    current = config.get("output.mode")
    canonical = OutputMode.migrate(current).value
    if canonical == current:
        return
    _logger.info("Migrating output mode '%s' -> '%s'.", current, canonical)
    config.set("output.mode", canonical)
    config.save()


def migrate_language(config: ConfigurationStore) -> None:
    """Rewrite a language Qwen3-ASR isn't held to (``None``, ``"auto"``, or one the old list offered) to ``"en"``."""
    current = config.get("transcription.language")
    if current in LANGUAGE_NAMES:
        return
    _logger.info("Migrating transcription language %r -> 'en'.", current)
    config.set("transcription.language", "en")
    config.save()


def migrate_stale_batch_block(config: ConfigurationStore) -> None:
    """Drop the ``batch`` block an abandoned feature left behind; its values mean nothing now."""
    document = config.get_all()
    if "batch" not in document:
        return
    _logger.info("Removing the stale 'batch' settings block.")
    del document["batch"]
    config.replace_all(document)
    config.save()


def migrate_hotkey_bindings(config: ConfigurationStore) -> None:
    """Turn a single ``hotkey.combination``/``hotkey.mode`` into ``hotkey.bindings``."""
    if not migrate_legacy_hotkey(config):
        return
    _logger.info("Migrated the hotkey to shortcut bindings.")
    config.save()


def migrate_paper_colourway(config: ConfigurationStore) -> None:
    """Move Paper's own ``ui.paper_colourway`` into ``ui.colourways``, which holds every theme's."""
    if not fold_paper_colourway(config):
        return
    _logger.info("Moved Paper's colourway into the colourways of every theme.")
    config.save()
