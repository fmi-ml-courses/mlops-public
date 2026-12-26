"""Общие требования для сборки практикума и CI."""

import hashlib
import json
import re


def template_digest(nb):
    """Формат сохранения Jupyter, выводы и изменения Markdown не меняют код шаблона."""
    code = ["".join(c["source"]).strip() for c in nb["cells"] if c["cell_type"] == "code"]
    return hashlib.sha256(json.dumps(code, ensure_ascii=False).encode()).hexdigest()


def use_full_mode(nb):
    """Переключить настройку в исполняемой копии. Исходный файл не меняется."""
    setting = re.compile(r"(?m)^(FAST_DEV_RUN[ \t]*(?::[ \t]*bool[ \t]*)?=[ \t]*)(?:True|False)(?=[ \t]*(?:#|$))")
    for cell in nb.cells:
        if cell.cell_type == "code":
            source, changed = setting.subn(r"\g<1>False", cell.source, count=1)
            if changed:
                cell.source = source
                return True
    return False


# Обязательные артефакты лабораторных: имя файла -> описание.
REQUIRED_ARTIFACTS: dict[str, dict[str, str]] = {
    "lab_01_repo_layout_reproducibility": {
        "config.yaml": "конфигурация эксперимента",
        "run_record.json": "метрики + конфиг + хеш данных",
        "reproducibility.json": "вердикт воспроизводимости",
        "dataset_manifest.json": "манифест датасета",
    },
    "lab_02_docker_containerization": {
        "image_report.json": "отчёт о размерах образов",
        "docker-compose.lab.yml": "compose-манифест",
        "digest_policy.json": "политика digest-pinning",
    },
    "lab_03_dvc_data_versioning": {
        "dvc_meta.json": "метаданные версий данных",
        "lineage.json": "связь метрик с версиями данных",
        "versioning_summary.json": "итоговая сводка",
    },
    "lab_04_experiment_tracking_mlflow": {
        "best_run.json": "лучший запуск серии",
    },
    "lab_05_pipeline_registry_quality_gate": {
        "gate.json": "решение quality gate",
        "registry.json": "состояние registry",
        "rollback.json": "история отката",
    },
    "lab_06_inference_api_fastapi": {
        "service.py": "фабрика FastAPI",
        "openapi.json": "схема API",
        "api_contract.json": "проверка контракта API",
        "load_report.json": "p50/p95/p99, RPS, error rate",
        "bottleneck_report.json": "сравнение одиночного и батч-инференса",
    },
    "lab_07_testing_ci_quality_gates": {
        "pytest_report.json": "отчёт pytest",
        "negative_control.json": "проверка блокировки",
        "ci_config.yml": "CI-манифест стадий",
    },
    "lab_08_monitoring_drift_evidently": {
        "drift_report.json": "drift-отчёт по признакам",
        "retrain_decision.json": "правило переобучения",
        "dashboard_snapshot.json": "снимок дашборда",
    },
    "lab_09_slurm_jobs_analysis": {
        "sbatch_spec.json": "спецификация задания",
        "job_outcomes.json": "состояния заданий",
        "sacct_summary.csv": "диагностика запусков",
        "gpu_run_analysis.json": "разбор учебного профиля GPU",
    },
    "lab_10_llm_local_inference": {
        "memory_table.csv": "память весов и KV",
        "quantization_benchmark.csv": "бенчмарк битностей",
        "prompt_sensitivity.csv": "чувствительность к промпту",
        "laptop_verdicts.csv": "пригодность конфигураций",
    },
    "lab_11_llm_serving_benchmarks": {
        "serving_summary.csv": "сводка профилей",
        "backend_comparison.json": "сравнение учебных профилей",
        "operating_point.json": "рабочая точка под SLO",
        "interpretation.json": "интерпретация различий",
    },
    "lab_12_distributed_inference_planning": {
        "memory_plan.csv": "план памяти",
        "gpu_plan.csv": "схема параллелизма",
        "deployment_options.json": "варианты развертывания",
        "multinode_analysis.json": "диагностика запуска на нескольких узлах",
        "deployment_recommendations.json": "итоговые рекомендации",
    },
}

for required in REQUIRED_ARTIFACTS.values():
    required["incident.json"] = "решение задачи для защиты"
