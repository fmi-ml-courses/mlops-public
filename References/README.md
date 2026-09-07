# Материалы к курсу «MLOps и эксплуатация ML/LLM-систем»

Материалы сгруппированы по занятиям. Основу составляют официальная документация проектов, открытые статьи и ключевые научные работы; при подготовке конкретного семестра следует зафиксировать версии используемых инструментов и Docker-образов.

## 1. MLOps и жизненный цикл ML-системы

- Google Cloud — [MLOps: Continuous delivery and automation pipelines in machine learning](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning).
- Sculley et al. — [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html).
- Made With ML — [MLOps course](https://madewithml.com/courses/mlops/).
- The Twelve-Factor App — [методология построения сервисов](https://12factor.net/).
- uv — [официальная документация](https://docs.astral.sh/uv/).

## 2. Docker, OCI и контейнеризация

- Docker — [Dockerfile reference](https://docs.docker.com/reference/dockerfile/).
- Docker — [Multi-stage builds](https://docs.docker.com/build/building/multi-stage/).
- Docker — [Push an image to a registry](https://docs.docker.com/reference/cli/docker/image/push/).
- Open Container Initiative — [OCI specifications](https://opencontainers.org/).
- NVIDIA — [Container Toolkit documentation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html).
- Docker — [Build secrets](https://docs.docker.com/build/building/secrets/).

## 3. Версионирование данных и артефактов

- DVC — [Get Started](https://dvc.org/doc/start).
- DVC — [Data and model versioning](https://dvc.org/doc/user-guide/data-management/data-versioning).
- MinIO — [официальная документация](https://min.io/docs/minio/linux/index.html).
- lakeFS — [Data version control concepts](https://docs.lakefs.io/understand/model.html).
- Feast — [Introduction to feature stores](https://docs.feast.dev/).

## 4. Experiment tracking: MLflow и ClearML

- MLflow — [Experiment Tracking](https://mlflow.org/docs/latest/ml/tracking/).
- MLflow — [Tracking Server](https://mlflow.org/docs/latest/ml/tracking/server/).
- MLflow — [Model Registry](https://mlflow.org/docs/latest/ml/model-registry/).
- ClearML — [официальная документация](https://clear.ml/docs/latest/docs/).
- ClearML — [Task concepts](https://clear.ml/docs/latest/docs/fundamentals/task/).
- Weights & Biases — [Experiments documentation](https://docs.wandb.ai/guides/track/).

## 5. ML-пайплайны и Model Registry

- Apache Airflow — [Tutorial](https://airflow.apache.org/docs/apache-airflow/stable/tutorial/index.html).
- Prefect — [Build workflows](https://docs.prefect.io/).
- ClearML — [Pipelines](https://clear.ml/docs/latest/docs/pipelines/).
- ClearML — [PipelineController](https://clear.ml/docs/latest/docs/guides/pipeline/pipeline_controller/).
- MLflow — [Model Registry workflows](https://mlflow.org/docs/latest/ml/model-registry/workflow/).
- MLflow — [Model aliases and tags](https://mlflow.org/docs/latest/ml/model-registry/).

## 6. Production-инференс Classic ML

- FastAPI — [Tutorial](https://fastapi.tiangolo.com/tutorial/).
- FastAPI — [Deployment concepts](https://fastapi.tiangolo.com/deployment/concepts/).
- MLflow — [Model deployment](https://mlflow.org/docs/latest/ml/deployment/).
- BentoML — [Model serving documentation](https://docs.bentoml.com/).
- Locust — [Writing a load test](https://docs.locust.io/en/stable/writing-a-locustfile.html).
- OpenAPI — [Specification](https://spec.openapis.org/oas/latest.html).

## 7. Тестирование и CI/CD

- pytest — [официальная документация](https://docs.pytest.org/en/stable/).
- GitLab — [CI/CD documentation](https://docs.gitlab.com/ci/).
- GitHub — [Understanding GitHub Actions](https://docs.github.com/en/actions/about-github-actions/understanding-github-actions).
- Pandera — [DataFrame validation](https://pandera.readthedocs.io/en/stable/).
- Great Expectations — [официальная документация](https://docs.greatexpectations.io/).
- Trivy — [Container image scanning](https://trivy.dev/latest/docs/).

## 8. Мониторинг, observability и drift

- Prometheus — [Overview](https://prometheus.io/docs/introduction/overview/).
- Prometheus — [Instrumentation practices](https://prometheus.io/docs/practices/instrumentation/).
- Grafana — [официальная документация](https://grafana.com/docs/grafana/latest/).
- OpenTelemetry — [официальная документация](https://opentelemetry.io/docs/).
- Evidently — [официальная документация](https://docs.evidentlyai.com/).
- Google — [Site Reliability Engineering book](https://sre.google/sre-book/table-of-contents/).

## 9. Slurm и HPC-контейнеры

- Slurm — [`sbatch` documentation](https://slurm.schedmd.com/sbatch.html).
- Slurm — [Job state codes](https://slurm.schedmd.com/job_state_codes.html).
- NVIDIA — [Enroot](https://github.com/NVIDIA/enroot).
- NVIDIA — [Pyxis](https://github.com/NVIDIA/pyxis).

## 10. Ollama, llama.cpp, квантизация и edge

- Ollama — [официальная документация](https://docs.ollama.com/).
- llama.cpp — [GitHub repository](https://github.com/ggml-org/llama.cpp).
- Hugging Face — [GGUF and llama.cpp](https://huggingface.co/docs/hub/gguf-llamacpp).
- Hugging Face — [Bitsandbytes quantization](https://huggingface.co/docs/transformers/quantization/bitsandbytes).
- PyTorch — [ExecuTorch documentation](https://docs.pytorch.org/executorch/stable/index.html).
- Apple — [Core ML Tools documentation](https://apple.github.io/coremltools/docs-guides/).

## 11. vLLM и SGLang

- vLLM — [официальная документация](https://docs.vllm.ai/).
- vLLM — [OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/).
- vLLM — [Metrics](https://docs.vllm.ai/en/latest/design/metrics/).
- Kwon et al. — [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180).
- SGLang — [официальная документация](https://docs.sglang.ai/).
- SGLang — [GitHub repository](https://github.com/sgl-project/sglang).
- Zheng et al. — [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104).

## 12. Распределённый инференс и мультинод

- vLLM — [Distributed serving](https://docs.vllm.ai/en/latest/serving/distributed_serving/).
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

