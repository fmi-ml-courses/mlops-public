#!/usr/bin/env python3
"""Проверка ноутбуков из корня курса. Примеры запуска приведены в labs/README.md.

В режиме auto нетронутые шаблоны проверяются только на работоспособность.
Любой изменённый код, запрос all или --strict-todo требуют полного решения.
Коды возврата: 0 — проверки пройдены, 1 — работа отклонена, 2 — ошибка запуска.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from course_contract import REQUIRED_ARTIFACTS, template_digest, use_full_mode

REPO_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_PENALTY_CONFIG = {
    "penalty_per_cell_error": 1,
    "penalty_per_missing_artifact": 1,
    "penalty_per_leftover_todo": 1,
    "penalty_kernel_crash": 1,
}


def load_penalty_config(path: Path | None) -> dict:
    config = dict(DEFAULT_PENALTY_CONFIG)
    if path is not None:
        text = path.read_text()
        if path.suffix in {".yaml", ".yml"}:
            import yaml
            loaded = yaml.safe_load(text) or {}
        else:
            loaded = json.loads(text)
        for key, value in loaded.items():
            if key in config and value is not None:
                config[key] = value
    return config


def has_placeholder(cell) -> bool:
    """Считаем только исполняемую заглушку, даже если в комментарии есть её текст."""
    if cell.cell_type != "code":
        return False
    try:
        tree = ast.parse(cell.source)
    except SyntaxError:
        return False  # Синтаксические ошибки регистрирует ядро.
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise):
            name = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            if isinstance(name, ast.Name) and name.id == "NotImplementedError":
                return True
    return False


def add_checks(nb, lab):
    """Независимые ячейки существуют только в исполняемой копии."""
    n = int(lab[4:6])
    page = (REPO_ROOT / f"cases/{n:02}.md").read_text(encoding="utf-8")
    examples = page.split("### Пример вызова\n\n```python\n", 1)[1].split("\n```", 1)[0]
    checker = Path(__file__).with_name("result_checks.py").resolve()
    checks = {
        "results": (
            'assert FAST_DEV_RUN is False, "Для сдачи нужен полный режим FAST_DEV_RUN = False"\n'
            'import runpy as _runpy\n'
            f'_runpy.run_path({str(checker)!r})["validate"]({n}, {list(REQUIRED_ARTIFACTS[lab])!r}, globals())'
        ),
        "example": (
            examples + '\nimport json as _json\nfrom pathlib import Path as _Path\n'
            'assert _json.loads(_Path("artifacts/incident.json").read_text(encoding="utf-8")) == '
            '_json.loads(_json.dumps(result)), "incident.json не совпадает с первым примером"'
        ),
    }
    # Преподавательский комплект расширяет общую проверку. Публичный работает сам.
    if Path(__file__).with_name("incidents.py").is_file():
        from incidents import INCIDENTS
        checks["additional"] = INCIDENTS[n].checks
    for name, source in checks.items():
        cell = nbformat.v4.new_code_cell(source)
        cell.metadata["course_check"] = name
        nb.cells.append(cell)
    return list(checks)


def run_notebook(nb, lab_dir: Path):
    client = NotebookClient(
        nb, timeout=300, allow_errors=True, kernel_name="python3",
        resources={"metadata": {"path": str(lab_dir)}},
    )
    kernel_failed = False
    try:
        client.execute()
    except Exception as exc:  # noqa: BLE001
        print(f"WARN: kernel аварийно завершился: {type(exc).__name__}: {str(exc)[:200]}", file=sys.stderr)
        kernel_failed = True
    return kernel_failed


def collect_cell_errors(nb) -> tuple[list[dict], list[str], int]:
    """Возвращает (реальные ошибки, исполненные TODO-ячейки, всего ошибок)."""
    errors, todo_cells = [], []
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        cell_ref = cell.metadata.get("course_check", f"code[{idx}]")
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                errors.append({
                    "cell": cell_ref,
                    "ename": out.get("ename", "UnknownError"),
                    "evalue": (out.get("evalue") or "")[:200],
                })
                if out.get("ename") == "NotImplementedError":
                    todo_cells.append(cell_ref)
    real_errors = [e for e in errors if e["ename"] != "NotImplementedError"]
    return real_errors, todo_cells, len(errors)


def file_state(path: Path):
    if not path.is_file():
        return None
    stat = path.stat()
    return (stat.st_mtime_ns, stat.st_size, stat.st_ino)


def check_artifacts(lab: str, artifacts_dir: Path, before: dict) -> list[dict]:
    required = REQUIRED_ARTIFACTS.get(lab, {})
    if not required:
        return []
    missing = []
    for fname, desc in required.items():
        state = file_state(artifacts_dir / fname)
        if not state or not state[1] or state == before.get(fname):
            missing.append({"artifact": fname, "description": desc})
    return missing


def check_lab(lab, args):
    lab_dir = REPO_ROOT / "labs" / lab
    nb_path = Path(args.notebook) if args.notebook else lab_dir / "student.ipynb"
    config = load_penalty_config(Path(args.penalty_config) if args.penalty_config else Path(__file__).with_name("penalties.yaml"))
    artifacts = lab_dir / "artifacts"
    before = {name: file_state(artifacts / name) for name in REQUIRED_ARTIFACTS[lab]}
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        cell.metadata.pop("course_check", None)
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    hashes = json.loads(Path(__file__).with_name("template_hashes.json").read_text())
    trial = not args.strict_todo and args.lab != "all" and hashes[lab] == template_digest(nb)
    source_todo_cells = sum(has_placeholder(cell) for cell in nb.cells)
    checks = []
    if not trial:
        use_full_mode(nb)
        if not source_todo_cells:
            checks = add_checks(nb, lab)
    kernel_failed = run_notebook(nb, lab_dir)
    real_errors, executed_todo_cells, total_errors = collect_cell_errors(nb)
    missing_artifacts = [] if trial else check_artifacts(lab, artifacts, before)
    unresolved = max(source_todo_cells, len(executed_todo_cells))
    results = {}
    for c in nb.cells:
        if "course_check" in c.metadata:
            ok = c.execution_count is not None and not any(o.output_type == "error" for o in c.outputs)
            results[c.metadata.course_check] = "PASS" if ok else "FAIL"
    if trial and len(executed_todo_cells) != source_todo_cells:
        real_errors.append({"cell": "template", "ename": "IncompleteRun",
                            "evalue": "Выполнены не все заготовки"})
    penalties = {
        "cell_errors": len(real_errors) * config["penalty_per_cell_error"],
        "missing_artifacts": len(missing_artifacts) * config["penalty_per_missing_artifact"],
        "unresolved_todos": (0 if trial else unresolved)
                            * config["penalty_per_leftover_todo"],
        "kernel_crash": config["penalty_kernel_crash"] if kernel_failed else 0,
    }
    total_penalty = sum(penalties.values())
    accepted = total_penalty == 0 and not real_errors and not kernel_failed and not missing_artifacts
    if not trial and (unresolved or not checks or any(results.get(k) != "PASS" for k in checks)):
        accepted = False

    report = {
        "lab": lab,
        "notebook": str(nb_path),
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "strict_todo": not trial,
        "checks": results,
        "total_errors": total_errors,
        "executed_todo_cells": executed_todo_cells,
        "source_todo_cells": source_todo_cells,
        "real_errors": real_errors,
        "missing_artifacts": missing_artifacts,
        "kernel_failed": kernel_failed,
        "penalties": penalties,
        "total_penalty": total_penalty,
        "status": ("TEMPLATE_OK" if trial else "ACCEPTED") if accepted else "REJECTED",
        "penalty_config": config,
    }

    out_dir = Path(args.output) if args.output else artifacts
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "check_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(json.dumps({
        "lab": lab,
        "status": report["status"],
        "checks": results,
        "total_penalty": total_penalty,
        "penalties": penalties,
        "real_errors": len(real_errors),
        "missing_artifacts": len(missing_artifacts),
    }, ensure_ascii=False, indent=2))
    if real_errors:
        print("\nОшибки ячеек:")
        for e in real_errors:
            print(f"- {e['cell']}: {e['ename']}: {e['evalue']}")
    if missing_artifacts:
        print("\nОтсутствующие, пустые или оставшиеся от предыдущего запуска артефакты:")
        for m in missing_artifacts:
            print(f"- {m['artifact']} ({m['description']})")

    return 0 if accepted else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Проверка студенческой работы MLOps")
    parser.add_argument("--lab", required=True, help="номер 01–12, имя каталога, auto или all")
    parser.add_argument("--notebook", help="путь к ноутбуку одной работы")
    parser.add_argument("--penalty-config", help="YAML/JSON с весами штрафов")
    parser.add_argument("--output", help="каталог отчёта одной работы")
    parser.add_argument("--strict-todo", action="store_true", help="требовать решение даже для шаблона")
    args = parser.parse_args()
    labs = list(REQUIRED_ARTIFACTS)
    if args.lab in ("all", "auto"):
        if args.notebook or args.output:
            parser.error("--notebook и --output требуют выбора одной работы")
    else:
        labs = [name for name in labs if args.lab in {name, name[4:6], str(int(name[4:6]))}]
        if not labs:
            parser.error(f"неизвестная лабораторная {args.lab}")
    status = 0
    for lab in labs:
        try:
            status = max(status, check_lab(lab, args))
        except Exception as exc:
            status = 2
            error = {"lab": lab, "status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
            folder = Path(args.output) if args.output else REPO_ROOT / "labs" / lab / "artifacts"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "check_report.json").write_text(json.dumps(error, ensure_ascii=False, indent=2))
            print(error, file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main())
