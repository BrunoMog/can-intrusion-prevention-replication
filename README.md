# CAN-IPS: Sistema de Prevenção de Intrusão Pré-EOF para Barramentos CAN 2.0A

[![CI](https://github.com/BrunoMog/can-intrusion-prevention-replication/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BrunoMog/can-intrusion-prevention-replication/actions/workflows/ci.yml)
[![C11 Lock-Free](https://img.shields.io/badge/C11-TSan%20%2F%20ASan%206%2F6-brightgreen.svg)](v2/results/tsan_asan_report.json)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Institution: UFPE / CIn](https://img.shields.io/badge/Institution-UFPE%20%2F%20CIn-red.svg)](https://www.cin.ufpe.br/)

O barramento automotivo **CAN (*Controller Area Network*)** não possui autenticação nativa: qualquer atacante que obtenha acesso à rede consegue injetar quadros forjados em *broadcast*. Este projeto propõe e avalia um **Sistema de Prevenção de Intrusão (IPS) ativo pré-EOF** para **CAN 2.0A (`500 kbps`, `DLC = 8`)**, concebido para operar como um nó autônomo de baixo custo **sem modificar as ECUs existentes**, invalidando quadros maliciosos ainda durante a transmissão (injeção de 6 bits dominantes `000000` antes do fim do quadro) enquanto protege a disponibilidade das ECUs legítimas contra *Bus-Off*.

O sistema usa como referência e *baseline* de comparação o IPS pré-EOF de 5 bytes de **Araujo-Filho *et al.* (IEEE Access, 2021)** ([DOI: 10.1109/ACCESS.2021.3136147](https://doi.org/10.1109/ACCESS.2021.3136147)), estendendo a ideia para tratar quatro limitações críticas: **ataques focados nos últimos bytes (`D5..D7`)**, **manipulações furtivas dentro da faixa válida de um ID**, **contradições físicas entre IDs diferentes** e **auto-indução de *Bus-Off* por falsos positivos**.

> **Estado da implementação e versionamento:** a arquitetura descrita abaixo representa o **desenho integrado pretendido** do sistema. Atualmente, os núcleos críticos de inferência, caches e primitivas concorrentes estão implementados em ISO C11 ([`v2/csrc/`](v2/csrc/)) e verificados em testes unitários e de estresse concorrente, enquanto a orquestração completa da política executa no simulador discreto em Python via `ctypes` ([`v2/sim_can_v2.py`](v2/sim_can_v2.py)). A integração em serviço multithread único em C e a validação física em hardware permanecem como etapas futuras.  
> **Nota de versão:** a tag congelada `v2.0` (`4c4f816`) preserva o código e os resultados experimentais da avaliação; commits posteriores em `main` apenas reorganizaram a estrutura de pastas/documentação e reexecutaram a suíte de testes sem alterar algoritmos.

> **Leitura detalhada:** veja a visão técnica completa com metodologia, simulador, gráficos de ataques e resultados em [`docs/visao_geral_sistema.md`](docs/visao_geral_sistema.md) e o levantamento do estado da arte pós-2021 em [`docs/revisao_bibliografica_can_ips.md`](docs/revisao_bibliografica_can_ips.md).

---

## Arquitetura Proposta

O desenho arquitetural combina **execução síncrona durante o envio do quadro** com **verificação assíncrona pós-EOF**, organizado em **4 fases**, **3 threads** e **4 estruturas de cache/memória em ISO C11** (usando primitivas atômicas de 8 e 32 bits exigidas como *lock-free* no alvo de compilação via `_Static_assert`). Em um quadro CAN 2.0A nominal de 8 bytes (`108 bits = 216 µs` a `500 kbps`, sem *bit stuffing* nem *intermission*):

![Arquitetura do Sistema CAN-IPS](docs/figures/arquitetura_sistema.png)

### O que cada fase faz
* **Fase A (chegada do `CAN ID` — janela de processamento disponível durante a transmissão de `D0..D4`, orçamento `60 µs`):** valida o `CAN ID` na lista de IDs conhecidos (IDs desconhecidos em modo provisionado são marcados para invalidação), verifica desvios bruscos de cadência (`Δt`) e pré-computa o payload esperado para os 5 primeiros bytes usando dois mecanismos causais leves: um **preditor autorregressivo `AR(4)` quantizado (`int16`)** sobre os últimos 4 quadros benignos daquele ID (tratando contadores modulares `mod 256` e bytes multiplexados) e, de forma opcional, uma **micro-atenção entre IDs (*Cross-ID*)** sobre chaves já pré-computadas de parceiros físicos correlacionados.
* **Fase B1 (chegada do 5º byte `D4` — janela nominal de `84 µs` até início do EOF / `86 µs` até o 1º bit do EOF):** combina consulta às caches rápidas, um **Isolation Forest de 5 bytes quantizado (`Q8.8`)** e os desvios frente às previsões da Fase A em **3 zonas de decisão**:
  * **`ALLOW` (zona segura):** libera o quadro (enviando amostragem à Fase C conforme a carga da fila);
  * **`SOFT_SUSPECT` (zona ambígua):** não invalida o 1º quadro (*First-Frame Exposure*), enviando o payload completo de 8 bytes para a Fase C interromper a rajada a partir do 2º quadro;
  * **`HARD_ANOMALY` (anomalia severa):** invalida o quadro **imediatamente em `D4`** no barramento antes mesmo da chegada de `D5..D7`.
  * **Proteção contra *Bus-Off* (*Anti-Latch-Up*):** desvios originados apenas por estado/histórico (cadência, `AR(4)` ou atenção) nunca disparam `HARD_ANOMALY` direto em `D4` — elevam o quadro no máximo a `SOFT_SUSPECT` para confirmação, evitando que um erro de estado trave o detector e derrube uma ECU legítima.
* **Fase B2 (chegada do 8º byte `D7` — janela nominal de `36 µs` até início do EOF / `38 µs` até o 1º bit do EOF):** audita os últimos 3 bytes (`D5..D7`) para quadros aceitos via `ALLOW` (se o sufixo divergir do esperado, revoga a permissão e coloca o prefixo em quarentena para auditoria assíncrona) e consulta a cache exata de 8 bytes (`BLOCK_FULL`), invalidando o quadro ainda antes do EOF quando o ataque completo já foi confirmado anteriormente.
* **Fase C (pós-EOF, assíncrona):** avalia os 8 bytes completos com *Isolation Forest* 8B, preditor temporal 8B e confirmação *Cross-ID* usando um *snapshot* congelado do contexto no instante do quadro (impedindo vazamento de quadros futuros). Exige confirmação persistente (histerese `k = 2`) antes de ativar bloqueios temporários e só grava quadros confirmados normais no histórico para evitar envenenamento de cache.

### Separação de threads e caches (ISO C11)

| Componente | Responsabilidade |
| :--- | :--- |
| **Thread 1** *(Caminho crítico)* | Executa Fases **A, B1 e B2** em modo **somente leitura** sobre *SPSC Triple Buffers* e *Seqlocks* (sem *mutex* e com política *Fail-Closed* sob contenção; primitivas de 8/32 bits verificadas via `_Static_assert` para `_LOCK_FREE == 2` no alvo compilado). |
| **Thread 2** *(Escritor único)* | Única *thread* com permissão de escrita após a Fase C: atualiza as 3 caches de decisão, o histórico por ID e pré-computa as chaves da atenção usadas pela Thread 1. |
| **Thread 3** *(2º Estágio)* | Consome a fila acotada de quadros com *snapshot* causal, executa a análise completa de 8 bytes e repassa os vereditos para a Thread 2. |
| **3 Caches de Decisão** | `ALLOW` (prefixo 5B vinculado ao sufixo 3B), `BLOCK_PREFIX` (prefixos confirmados anômalos) e `BLOCK_FULL` (chave exata de 75 bits: `ID + 8 bytes`). |
| **Cache de Histórico / KV por ID** | Mantém estado temporal intra-ID e tabela `PerIdKVCache` indexada por ID (até 128 entradas, evitando que IDs rápidos expulsem parceiros lentos). |

---

## Principais Resultados

Medições obtidas nos núcleos ISO C11 compilados (`-O3 -std=c11`, relógio `CLOCK_MONOTONIC_RAW`) integrados ao simulador discreto de eventos com modelagem temporal e de confinamento de erros CAN 2.0A (`TEC += 8` modelado para abortos simulados; particionamento estritamente cronológico, zero embaralhamento):

| Dimensão Avaliada | Resultado da Arquitetura Final | Comparação / Referência |
| :--- | :--- | :--- |
| **Ataques clássicos** (*Replay*, *DoS*, *Speedometer*, *Fuzzing*) | **`96,6% – 100%`** (*Replay/DoS/Speed.*) · **`82,5% – 99,9%`** (*Fuzzing*) | Reduz pela metade a disrupção benigna em *Replay* (`1,89% → 0,98%`) e *DoS* (`2,59% → 1,27%`). |
| **Adulteração de sufixo (`D5..D7`)** | **`89,5%`** em sufixo recorrente via `BLOCK_FULL` em `D7` | `0,0%` no baseline de 5 bytes (`0,0%` também se o prefixo muda a cada quadro — limite físico de `D4`). |
| **Ataques furtivos intra-ID** (*in-cadence / in-range*) | **`84,2%`** (*Step*), **`82,8%`** (*Ramp*), **`83,3%`** (*Replay* cadenciado ativo) | Salto frente a `0,0% – 4,1%` sem o preditor `AR(4)` `int16`. |
| **Ataques *Cross-ID*** (módulo opcional de atenção) | **`+60,3 p.p.`** (*Renault Clio*) · **`+35,9 p.p.`** (*Opel Astra*), `+0,00 / +0,08 p.p.` disrupção | Piso intra-ID era `0–9,7%`; baseline linear explode disrupção para `+11,03 p.p.` (`3.875` *Bus-Offs*); `FIFO-16` cai para `+1,05 p.p.` (OA). |
| **Proteção contra *Bus-Off* (*Anti-Latch-Up*)** | **`147`** eventos de *Bus-Off* benigno (em 80k quadros *Opel* benigno) | Redução de **`22,3×`** frente a **`3.272`** eventos sem a invariante anti-*latch-up*. |
| **Latência, Memória e Verificação C11** | **`< 480 KiB`** RAM no caminho crítico C11 · `P99` máx. **`15,9 µs`** (`Fase A ≤ 2,2 µs`) | **`0`** estouros de prazo modelados em `204` simulações; **`6/6`** `TSan`/`ASan/UBSan` (`200k` quadros); **`9/9`** suítes Python locais ([`unit_tests_report.json`](v2/results/unit_tests_report.json), `5` no CI). |

> **Limites explícitos do protótipo atual:** (i) a orquestração completa roda hoje no simulador discreto em Python chamando os núcleos C11 via `ctypes` (os `< 480 KiB` referem-se ao caminho crítico C11, não ao 2º estágio em Python); (ii) as latências em host Linux não equivalem a garantia formal de WCET em microcontrolador; (iii) o módulo *Cross-ID* requer `≥ 2` parceiros frescos simultâneos e não atingiu o critério estrito de `+50 p.p.` simultâneos nos dois veículos no *Opel Astra*; (iv) `TSan`/`ASan`/`UBSan` validam os caminhos exercitados nos testes de estresse, não constituindo prova formal de ausência de *starvation* nem garantia *lock-free* universal fora dos alvos suportados; (v) controladores SPI como o `MCP2515` só liberam o quadro após o EOF, exigindo captura/atuação *bit-level* (ex.: `RP2040` PIO ou FPGA) em bancada física.

---

## Compilação, Sanitizadores e Testes

Requisitos: **Linux**, **`gcc`** (C11 + `TSan`/`ASan`/`UBSan`) e **Python `>= 3.10`**.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt

# 1. Compilar as 5 bibliotecas compartilhadas C11 (-Wall -Wextra -Werror)
make -C v2 all

# 2. Rodar os 6 testes concorrentes C11 sob TSan e ASan/UBSan
make -C v2 test_sanitizers

# 3. Rodar as 5 suítes Python contratuais (independentes de datasets externos)
python v2/test_step1c_caches.py
python v2/test_step1d_level1.py
python v2/test_step2b_level2.py
python v2/test_step2c_level2_policy.py
python v2/test_marco3_contracts.py
```

Para executar a suíte completa local (`python v2/run_all_tests.py`, `9/9` suítes incluindo testes com os datasets públicos) e os experimentos (`v2/run_step*.py`), baixe os datasets em `datasets/` (consulte os links em [`docs/visao_geral_sistema.md`](docs/visao_geral_sistema.md)). No GitHub Actions, o CI executa o build C11, os `6/6` testes sob `TSan`/`ASan/UBSan`, as `5` suítes Python independentes de datasets externos e a checagem de integridade dos relatórios JSON.

---

## Estrutura do Repositório

```text
.
├── .github/workflows/ci.yml              # CI: build C11 + TSan/ASan (6/6) + 5 suítes Python + integridade JSON
├── v2/                                   # Núcleos ISO C11, simulador CAN 2.0A, modelos, testes e JSONs
├── docs/
│   ├── visao_geral_sistema.md            # Documento técnico principal (arquitetura, simulador, plots e resultados)
│   ├── revisao_bibliografica_can_ips.md  # Levantamento da literatura pós-2021
│   ├── figures/                          # Diagramas e gráficos dos ataques furtivos e resultados
│   └── specs/                            # Especificações detalhadas (matemática, contratos T1–T11 e roadmap)
├── datasets/                             # Diretório para os datasets públicos (ignorado pelo git)
└── legacy_v1/                            # Replicação original da disciplina CIN0114 (tag v1.0, PoC e relatório)
```

---

## Autoria e Licença

* **Bruno Antonio dos Santos Bezerra** (`basb@cin.ufpe.br`) — Arquitetura atual (`v2/`) e replicação inicial (`legacy_v1/`)
* **Filipe Maciel Leicht** (`fml@cin.ufpe.br`) — Coautor da replicação inicial (`legacy_v1/`, CIN0114 — CIn/UFPE)

Distribuído sob a licença [MIT](https://opensource.org/licenses/MIT).
