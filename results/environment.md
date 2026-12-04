# Условия измерений

## Железо

- CPU: 11th Gen Intel(R) Core(TM) i5-1155G7 @ 2.50GHz
- Потоков доступно: 8
- RAM: 11.7 ГиБ
- ОС: Linux-5.15.167.4-microsoft-standard-WSL2-x86_64-with-glibc2.35
- Ядро: 5.15.167.4-microsoft-standard-WSL2
- Python: 3.10.12

## Движки

- llama.cpp: version: 1.0.0-dev (build 12720, commit 33aeb17f8)
- Ollama: 0.40.18
- версия llama.cpp взята у бинарника: в сырых записях `results/raw` поле `engine_version` у него пустое, потому что сервер не печатает версию в рабочий лог, а тогдашний код искал её там. Для новых прогонов исправлено

## Файлы моделей

| файл | размер, ГиБ | sha256 |
|---|---|---|
| Qwen3.5-2B-Q4_K_M.gguf | 1.19 | `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223` |
| Qwen3.5-2B-Q8_0.gguf | 1.87 | `1b04acba824817554f4ce23639bc8495ff70453b8fcb047900c731521021f2c1` |

## Параметры запуска

- `llama-q4km` (llama-server): -c 12288 -np 3 -t 8 -b 2048 -ub 512 -fa on
- `llama-q4km-kv8` (llama-server): -c 12288 -np 3 -t 8 -b 2048 -ub 512 -fa on -ctk q8_0 -ctv q8_0
- `ollama-q4km` (ollama): задаются Ollama (num_ctx 4096 на слот, num_thread 8, NUM_PARALLEL 3, FLASH_ATTENTION 1)
- `llama-q8km` (llama-server): -c 12288 -np 3 -t 8 -b 2048 -ub 512 -fa on
- общие для всех: контекст 12288 на сервер, 4096 на слот, 3 слота, 8 потоков, Flash Attention включён

## Промпты

- короткий: 95–105 токенов
- длинный: 2236–2244 токенов
- токены посчитаны самим движком (`prompt_n` в ответе)
- верхняя граница — ряд Ollama: у него в промпт добавлена строка обхода кеша, потому что выключить кеш флагом нельзя
