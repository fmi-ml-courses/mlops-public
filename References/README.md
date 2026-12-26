# Материалы к курсу «MLOps и эксплуатация ML/LLM-систем»

Материалы сгруппированы по занятиям. Основу составляют официальная документация проектов, открытые статьи и ключевые научные работы; при подготовке конкретного семестра следует зафиксировать версии используемых инструментов и Docker-образов.

## Как работать с источниками

Начните с [кратких разборов курса](../README.md#программа). Подготовьте прогноз до запуска кода, затем найдите в документации условие, при котором он перестанет выполняться. Ниже есть короткий маршрут по другим курсам и справочник по темам. Схемы, данные и задачи в этом проекте созданы для практикума.

### Курсы на русском языке

- [НИУ ВШЭ, материалы по MLOps и LLMOps](https://github.com/aesedeu/mlops-course). К занятиям 6 и 11 сопоставьте семинары по пакетному и онлайн-инференсу. У какого запроса есть индивидуальный срок ответа, а у какого процесса важнее время завершения всей партии?
- [Яндекс Практикум, программа курса по MLOps](https://practicum.yandex.ru/mlops/). К занятиям 4–6 проследите путь модели от эксперимента в MLflow до сервиса на FastAPI. Какие зависимости и артефакты понадобятся для запуска на другой машине?
- [Cloud.ru, инженерные практики ML-цикла](https://cloud.ru/education/mlops). К занятиям 5 и 9 сравните зависимости между шагами обучения с выделением вычислительных ресурсов. Какой из этих двух механизмов отвечает за повтор после сбоя?

### Курсы на английском языке

- [DataTalks.Club, MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp). Сопоставьте этапы итогового проекта с нашим [решением о выпуске](../cases/project.md). Выберите один артефакт, по которому другой инженер проверит происхождение модели.
- [Made With ML, Testing Machine Learning Systems](https://madewithml.com/courses/mlops/testing/). К занятию 7 разделите тесты кода, данных и поведения модели. Для каждого назовите дефект, который пропустят остальные проверки.
- [Full Stack Deep Learning, Continual Learning](https://fullstackdeeplearning.com/course/2022/lecture-6-continual-learning/). К занятию 8 составьте таблицу сигналов, доступных сразу и после прихода меток. Какие решения придётся отложить?

### Точные вопросы к документации

| Перед практикой | Что проверить |
|---|---|
| 01–02 | [В какой момент разделять выборку](https://scikit-learn.org/stable/common_pitfalls.html) и [когда Docker перестаёт использовать кеш](https://docs.docker.com/build/cache/invalidation/). |
| 03–04 | Что делает [dvc checkout](https://doc.dvc.org/command-reference/checkout), когда нужен [dvc pull](https://doc.dvc.org/command-reference/pull) и [какие сведения MLflow связывает с запуском](https://mlflow.org/docs/latest/ml/tracking/). |
| 05–06 | [Как переназначить алиас модели](https://mlflow.org/docs/latest/ml/model-registry/), [когда контейнер готов к трафику](https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/) и [как выбрать контрольную группу](https://sre.google/workbook/canarying-releases/). |
| 07–08 | [Как составить тесты с несколькими наборами входов](https://docs.pytest.org/en/stable/how-to/parametrize.html) и [как Evidently сравнивает распределения](https://docs.evidentlyai.com/metrics/explainer_drift). |
| 09–10 | Что показывает [MaxRSS](https://slurm.schedmd.com/sacct.html), как задаётся [запрос GPU](https://slurm.schedmd.com/gres.html) и [как меняется способ хранения KV](https://huggingface.co/docs/transformers/kv_cache). |
| 11–12 | Сопоставьте [определения метрик NVIDIA](https://docs.nvidia.com/nim/benchmarking/llm/metrics), [ограничения goodput в vLLM](https://docs.vllm.ai/en/stable/cli/bench/serve/) и [варианты параллелизма](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/). |

## 1. MLOps и жизненный цикл ML-системы

**Для обсуждения и работы на стенде**

Выпишите, что изменится при переходе от ручного обучения к автоматическому запуску по событию и к CI/CD самого пайплайна. Разделите ответственность за код, данные и эксплуатацию. Для работы на стенде вынесите `train_run` в `src/`, параметры в `configs/`, создайте Makefile с целью `train`. После сборки окружения в чистом каталоге сравните состав валидации и метрики.

- Google Cloud — [MLOps: Continuous delivery and automation pipelines in machine learning](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning).
- Sculley et al. — [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html).
- Made With ML — [MLOps course](https://madewithml.com/courses/mlops/).
- The Twelve-Factor App — [методология построения сервисов](https://12factor.net/).
- uv — [официальная документация](https://docs.astral.sh/uv/).

## 2. Docker, OCI и контейнеризация

**Для обсуждения и работы на стенде**

Проследите, где проходит граница между компилятором и средой исполнения. Для расширенной практики соберите multi-stage образ, подключите модель из тома и проверьте сеть и healthcheck в Docker Compose. Повторите сборку после правки `src/`. В учебном registry сравните запуск по тегу и digest. Объясните, какие дополнительные требования появляются у GPU-контейнера.

- Docker — [Dockerfile reference](https://docs.docker.com/reference/dockerfile/).
- Docker — [Multi-stage builds](https://docs.docker.com/build/building/multi-stage/).
- Docker — [Push an image to a registry](https://docs.docker.com/reference/cli/docker/image/push/).
- Open Container Initiative — [OCI specifications](https://opencontainers.org/).
- NVIDIA — [Container Toolkit documentation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html).
- Docker — [Build secrets](https://docs.docker.com/build/building/secrets/).

## 3. Версионирование данных и артефактов

**Для обсуждения и работы на стенде**

Нарисуйте цепочку от коммита до прогноза. С локальным DVC remote или MinIO зафиксируйте два снимка и восстановите первый из чистого клона. Проверьте происхождение признаков и доступность значений на момент прогноза. На каком этапе feature store поможет уменьшить расхождение обучения и инференса?

- DVC — [Get Started](https://dvc.org/doc/start).
- DVC — [Версии данных и моделей, пошаговый пример](https://doc.dvc.org/example-scenarios/versioning-data-and-models/tutorial).
- DVC и MinIO — [настройка S3-совместимого хранилища](https://doc.dvc.org/user-guide/data-management/remote-storage/amazon-s3). Найдите параметр `endpointurl` и объясните его роль при смене хранилища.
- lakeFS — [Data version control concepts](https://docs.lakefs.io/understand/model.html).
- Feast — [Introduction to feature stores](https://docs.feast.dev/).

## 4. Experiment tracking: MLflow и ClearML

**Для обсуждения и работы на стенде**

Сопоставьте способы организации запусков в MLflow, ClearML и W&B. Подключите Tracking Server и повторите одну серию из практики. Сравните с запуском в ClearML. Какие данные лежат в хранилище метаданных, какие в хранилище файлов и что потребуется для удалённого исполнения?

- MLflow — [Experiment Tracking](https://mlflow.org/docs/latest/ml/tracking/).
- MLflow — [Tracking Server](https://mlflow.org/docs/latest/ml/tracking/server/).
- MLflow — [Model Registry](https://mlflow.org/docs/latest/ml/model-registry/).
- ClearML — [официальная документация](https://clear.ml/docs/latest/docs/).
- ClearML — [Task concepts](https://clear.ml/docs/latest/docs/fundamentals/task/).
- Weights & Biases — [Experiments documentation](https://docs.wandb.ai/guides/track/).

## 5. ML-пайплайны и Model Registry

**Для обсуждения и работы на стенде**

Перенесите граф обучения в один из инструментов ниже. Имитируйте временную недоступность источника и отдельно отказ проверки качества. Для каждой ошибки обоснуйте политику повторов. Покажите, как одобрить версию, не потеряв возможность вернуть предыдущую.

- Apache Airflow — [Tutorial](https://airflow.apache.org/docs/apache-airflow/stable/tutorial/index.html).
- Prefect — [Build workflows](https://docs.prefect.io/).
- ClearML — [Pipelines](https://clear.ml/docs/latest/docs/pipelines/).
- ClearML — [PipelineController](https://clear.ml/docs/latest/docs/guides/pipeline/pipeline_controller/).
- MLflow — [Model Registry workflows](https://mlflow.org/docs/latest/ml/model-registry/workflow/).
- MLflow — [Model aliases and tags](https://mlflow.org/docs/latest/ml/model-registry/).

## 6. Production-инференс Classic ML

**Для обсуждения и работы на стенде**

Выберите между обработкой одного запроса, потока событий и пакета. Для HTTP-сервиса вынесите модель в процесс ASGI, прогрейте её и сравните последовательную и конкурентную нагрузку. Отдельно измерьте время клиентского запроса и вызова модели. Как вычислить долю времени, проведённую в очереди?

- FastAPI — [Tutorial](https://fastapi.tiangolo.com/tutorial/).
- FastAPI — [Deployment concepts](https://fastapi.tiangolo.com/deployment/concepts/).
- MLflow — [Model deployment](https://mlflow.org/docs/latest/ml/deployment/).
- BentoML — [исходный код и примеры развёртывания моделей](https://github.com/bentoml/BentoML).
- Locust — [Writing a load test](https://docs.locust.io/en/stable/writing-a-locustfile.html).
- OpenAPI — [Specification](https://spec.openapis.org/oas/latest.html).

## 7. Тестирование и CI/CD

**Для обсуждения и работы на стенде**

Сопоставьте unit-, contract-, интеграционные и сквозные тесты на одном дефекте. Для расширения подготовьте CI с проверкой схемы, модельным порогом и сканированием образа. Намеренно нарушьте одну проверку и покажите в журнале, что задание публикации на учебный стенд не запускалось.

- pytest — [официальная документация](https://docs.pytest.org/en/stable/).
- GitLab — [CI/CD documentation](https://docs.gitlab.com/ci/).
- GitHub — [Understanding GitHub Actions](https://docs.github.com/en/actions/about-github-actions/understanding-github-actions).
- Pandera — [DataFrame validation](https://pandera.readthedocs.io/en/stable/).
- Great Expectations — [официальная документация](https://docs.greatexpectations.io/).
- Trivy — [Container image scanning](https://trivy.dev/latest/docs/).

## 8. Мониторинг, observability и drift

**Для обсуждения и работы на стенде**

На примере медленного ответа выберите метрику для алерта, поля структурированного лога и границы трассировки. Разделите внутреннюю цель SLO и обязательство SLA. Для стенда добавьте Prometheus, дашборд Grafana и сравнение окон в Evidently. Согласуйте с владельцем продукта момент поступления меток.

- Prometheus — [Overview](https://prometheus.io/docs/introduction/overview/).
- Prometheus — [Instrumentation practices](https://prometheus.io/docs/practices/instrumentation/).
- Grafana — [официальная документация](https://grafana.com/docs/grafana/latest/).
- OpenTelemetry — [официальная документация](https://opentelemetry.io/docs/).
- Evidently — [официальная документация](https://docs.evidentlyai.com/).
- Google — [Site Reliability Engineering book](https://sre.google/sre-book/table-of-contents/).

## 9. Slurm и HPC-контейнеры

**Для обсуждения и работы на стенде**

Подготовьте скрипт `sbatch` с CPU, RAM, GPU, временем и выходным файлом. На стенде сопоставьте `squeue` и `sacct`. Проследите путь от OCI-образа до `.sqsh` в Enroot и запуска через Pyxis. Сравните время в очереди, подготовку окружения и полезное вычисление.

- Slurm — [`sbatch` documentation](https://slurm.schedmd.com/sbatch.html).
- Slurm — [Job state codes](https://slurm.schedmd.com/job_state_codes.html).
- NVIDIA — [Enroot](https://github.com/NVIDIA/enroot).
- NVIDIA — [Pyxis](https://github.com/NVIDIA/pyxis).

## 10. Ollama, llama.cpp, квантизация и edge

**Для обсуждения и работы на стенде**

Для одной небольшой модели сравните FP16, BF16, INT8 и INT4. Уточните фактический тип кеша. При наличии локальных весов сопоставьте Ollama и llama.cpp на одном GGUF и наборе промптов. Измерьте время первого токена, скорость декодирования, RAM и качество ответов. Для мобильного сценария проверьте ограничения ExecuTorch или Core ML.

- Ollama — [официальная документация](https://docs.ollama.com/).
- llama.cpp — [GitHub repository](https://github.com/ggml-org/llama.cpp).
- Hugging Face — [GGUF and llama.cpp](https://huggingface.co/docs/hub/gguf-llamacpp).
- Hugging Face — [Bitsandbytes quantization](https://huggingface.co/docs/transformers/quantization/bitsandbytes).
- PyTorch — [ExecuTorch documentation](https://docs.pytorch.org/executorch/stable/index.html).
- Apple — [Core ML Tools documentation](https://apple.github.io/coremltools/docs-guides/).

## 11. vLLM и SGLang

**Для обсуждения и работы на стенде**

Сопоставьте prefill, decode, непрерывное формирование батчей, страничный KV-кеш и спекулятивное декодирование. На двух совместимых HTTP API воспроизведите одну трассу. Зафиксируйте токены и времена получения фрагментов потока, отдельно изучите межтокенные интервалы. Какие данные потребуются, если клиент получает несколько токенов за раз?

- vLLM — [официальная документация](https://docs.vllm.ai/).
- vLLM — [OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/).
- vLLM — [Metrics](https://docs.vllm.ai/en/latest/design/metrics/).
- Kwon et al. — [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180).
- SGLang — [официальная документация](https://docs.sglang.ai/).
- SGLang — [GitHub repository](https://github.com/sgl-project/sglang).
- Zheng et al. — [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104).

## 12. Распределённый инференс и мультинод

**Для обсуждения и работы на стенде**

Разделите распределение модели, независимые реплики и распределение экспертов MoE. Рассмотрите запуск процессов через torchrun, размещение в Ray и коллективные операции NCCL. Сопоставьте NVLink, InfiniBand и Ethernet с характером обмена. При планировании rolling update учтите стоимость запроса, пик числа копий и права доступа к сервису.

- vLLM — [Distributed serving](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/).
- PyTorch — [Distributed communication package](https://docs.pytorch.org/docs/stable/distributed.html).
- PyTorch — [`torchrun`](https://docs.pytorch.org/docs/stable/elastic/run.html).
- NVIDIA — [NCCL User Guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/).
- Ray — [Core documentation](https://docs.ray.io/en/latest/ray-core/walkthrough.html).
- Hugging Face — [Distributed inference](https://huggingface.co/docs/transformers/perf_infer_gpu_multi).
- NVIDIA — [Multi-node collectives and networking overview](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html).

## Дополнительные материалы по безопасности и governance

- NIST — [AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework).
- OWASP — [Top 10 for Large Language Model Applications](https://genai.owasp.org/llm-top-10/).
- Google — [Model Cards for Model Reporting](https://research.google/pubs/model-cards-for-model-reporting/).
- Hugging Face — [Model Cards](https://huggingface.co/docs/hub/model-cards).
- MLflow — [Model signatures and input examples](https://mlflow.org/docs/latest/ml/model/signatures/).
