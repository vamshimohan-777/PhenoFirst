"""Shared bootstrap for the numbered pipeline scripts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from phenofirst import config  # noqa: E402
from phenofirst.coverage import MenuError, TestMenu  # noqa: E402
from phenofirst.engine import CalibrationError, PhenoFirstEngine, effective_model_config, load_calibration  # noqa: E402
from phenofirst.kb import KnowledgeBase  # noqa: E402


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--kb-dir", type=Path, default=config.KB_DIR, help="knowledge base directory")
    parser.add_argument("-v", "--verbose", action="store_true")


def add_menu_args(parser: argparse.ArgumentParser, required: bool = True) -> None:
    parser.add_argument(
        "--menu",
        type=Path,
        default=config.DEFAULT_MENU_PATH if required else None,
        help="the centre's test menu with real prices (default: config/test_menu.yaml)",
    )


def load_engine(
    kb_dir: Path, menu_path: Path | None, need_calibration: bool = True, menu: TestMenu | None = None
) -> PhenoFirstEngine:
    """Knowledge base + (tuned) model config + menu + calibration -> ready engine.

    Pass an already loaded 'menu' (e.g. unpriced test definitions) to use it instead of menu_path.
    """
    kb = KnowledgeBase.load(kb_dir)
    cfg = effective_model_config()
    if menu is None and menu_path is not None:
        menu = TestMenu.load(menu_path)
    p_explained, proband = 1.0, 1.0
    if need_calibration:
        cal = load_calibration()
        p_explained, proband = float(cal["p_explained"]), float(cal["proband_only_factor"])
    return PhenoFirstEngine(kb, cfg, menu, p_explained, proband)


def fail(message: str) -> None:
    print(f"\nERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


USER_ERRORS = (MenuError, CalibrationError, FileNotFoundError, ValueError)
