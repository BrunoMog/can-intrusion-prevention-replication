# Roadmap de Pesquisa e Evolução — CAN-IPS (Pós-v1.0)

**Branch:** `v2-research`  
**Base congelada (`v1.0`):** branch `main` (commit `c20022d` — entrega final da disciplina CIN0114, relatório IEEEtran de 15 páginas + replicação `Car-Hacking` e `Speedometer` + PoC 3-threads em C/Python com Dual-Cache e simulador cronológico CAN 2.0A).  
**Status atual:** **Marco 1 concluído e aprovado** em `v2/` (Nível 0 quantizado `uint8_t`+`Q8.8`, simulador CAN 2.0A `v2` fiel ao fio, 3 caches ISO C11 validadas com `TSan`/`ASan`, Nível 1 causal em C com `P99 = 154 ns` e invariante anti-*State-Freeze Latch-Up* validada em 7 cenários cronológicos); pronto para o planejamento do **Marco 2 (`AR(k=4)` / `Micro-MLP`)**.

## Questão Central de Pesquisa (`v2.0`)

> *"É possível incorporar contexto temporal causal e uma política calibrada de resposta graduada a um IPS ativo para CAN 2.0A, melhorando a detecção de ataques furtivos sem exceder a janela física de bloqueio pré-EOF e reduzindo a disrupção de tráfego legítimo e o risco de auto-indução de `Bus-Off`?"*

---

## 1. Separação de Versões e Gargalo Físico de Hardware

Para evitar misturar engenharia embarcada de captura em nível de bit com hipóteses científicas novas de detecção, a evolução do projeto divide-se em três marcos:

| Versão | Escopo Principal | Pré-requisito & Restrição Física |
| :--- | :--- | :--- |
| **`v1.0` (`main`)** | Replicação metodológica (`iForest` / `OCSVM`, `N = 1..8`, `DLC = 8`), generalização no *Prototype Speedometer*, análise estatística exploratória e PoC *Dual-Cache* em 3 *threads* com simulador cronológico CAN 2.0A. | Concluída e congelada. |
| **`v1.1` (Hardware / Port C puro)** | Portar Coordenador, filas e Cache 1/Cache 2 de Python para C puro (`pthreads` + tabelas estáticas + *SPSC Triple Buffering* / *Seqlock* atômico C11 + tick monotônico `uint64_t`) e validar a atuação pré-EOF em bancada real. | **Restrição crítica do `MCP2515`:** controladores SPI padrão (`MCP2515`) retêm os bits no *Message Assembly Buffer (MAB)* interno até o `EOF` antes de disparar interrupção em `RXB0`/`RXB1`, e não permitem leitura parcial do 5º byte em trânsito nem injeção arbitrária de 6 bits dominantes via SPI. A bancada física requer desserialização `CAN_RX` em nível de bit (*bit-unstuffing*) + *clamping* dominante direto em `CAN_TX` sobre o transceptor (`MCP2551`/`TJA1050`) via PIO (`RP2040`/`RP2350`, ex.: abordagem `can2040`), timer/GPIO de MCU dedicado ou *shim* CPLD/FPGA, descontando $T_{\text{rx\_decode}} + T_{\text{io/ipc}} + T_{\text{tx\_prop}} + T_{\text{os\_jitter}}$ do teto bruto de `86 µs` (ou executando Níveis 0–1 diretamente no mesmo MCU/PIO para eliminar o salto $T_{\text{io/ipc}}$ até uma Raspberry Pi 4). |
| **`v2.0` (Ampliação Científica)** | Políticas de cache seguras ao sufixo e decisão graduada calibrada (`Eixo 1`), contexto temporal causal em complexidade progressiva (`Eixo 2`) e protocolo experimental estritamente cronológico com métricas de exposição e impacto sistêmico (`Eixo 3`). | Execução incremental por marcos (*gates* de validação) sobre `v2-research`. |

---

## 2. Eixo 1 — Caches Seguras ao Sufixo, Concorrência Determinística e Decisão Graduada

A partir do diagnóstico da PoC `v1.0` e da auditoria crítica de segurança/concorrência (`docs/v2_arquitetura_matematica.md`), o `Eixo 1` estabelece seis fundações obrigatórias:

1. **Capacidade fixa em TODAS as estruturas (Cache 1, `Cache2_ALLOW`, `Cache2_BLOCK` e fila do Estágio 2):**
   * Alocação estática contígua em C visando **previsibilidade de cauda (`P99`/`Max`), localidade em cache L1/L2 e resistência a exaustão de memória sob *Fuzzing*/*DoS*** (eliminando o crescimento a `11.659+` chaves observado na Cache 1 em Python).
2. **Particionamento em Três Tabelas de Cache 2 (Prefixo em `D4` + Quarentena + Quadro Completo Pós-`D7`):**
   * **`Cache2_ALLOW`:** indexa `(CAN_ID, D0..D4)` no 5º byte vinculada ao sufixo aprovado `suffix_u24 = (D5, D6, D7)`; logo após `D7` (Fase B2), executa auditoria $\mathcal{O}(1)$ do sufixo recebido: se $S_{\text{rx}} \ne S_{\text{aprov}}$, revoga `Cache2_ALLOW`, coloca $P$ em **quarentena `PENDING_SUFFIX_AUDIT`** na `Cache 1` (mantendo quadros subsequentes de $P$ sob inspeção até a resposta do Estágio 2) e despacha ao `Worker_Stage2` (com **Fail-Closed pré-EOF pós-`D7`** se a fila $Q_{\max}$ estiver saturada).
   * **`Cache2_BLOCK_PREFIX`:** comparação exata de 51 bits (`11b ID + 40b prefixo`); só admite prefixos reprovados pelo Estágio 1 e confirmados com alta confiança pelo Estágio 2 ($s_2 < \tau_{\text{block\_cache}}$), com TTL curto limitado.
   * **`Cache2_BLOCK_FULL` (Prevenção de Reincidência de Sufixo Pré-EOF):** indexada por hash 64-bit com **comparação exata obrigatória da chave de 75 bits (`11b CAN_ID + 64b D0..D7`)**, consultada em $\mathcal{O}(1)$ (`~100–200 ns`) logo após `D7` (janela nominal de `38 µs` pré-EOF). Admissão sujeita a margem de alta confiança ($s_2 < \tau_{\text{block\_cache}}$, histerese opcional) + **TTL curto assimétrico** para evitar bloqueio persistente por falso positivo residual do Estágio 2. *(A 1ª ocorrência ou fuzzing de sufixo inédito sob prefixo benigno é assumida explicitamente como limite informacional de $N=5$).*
3. **Estudo comparativo de políticas de substituição (*Eviction*):**
   * Comparar `FIFO`, `LRU`, `TinyLFU` e `4-Way Set-Associative + Clock` sob orçamentos fixos (`256`–`2048` *slots*).
4. **Decisão em Três Zonas + Calibração Empírica Cronológica Ponta a Ponta:**
   * Substituir a binarização precoce por dois limiares ($\tau_{\text{hard}} < \tau_{\text{safe}}$) calibrados em bloco cronológico *held-out* visando a **taxa de disrupção benigna por quadro $\text{FPR}_{\text{e2e}}$** (monitorada globalmente e no pior `CAN ID`, com Bonferroni $\alpha / m$ e validação **ponta a ponta** incluindo caches e fila).
   * **Sem reivindicação *distribution-free* irrestrita (ACI adiado para extensão futura):** a **calibração estática cronológica ponta a ponta** é o único mecanismo dos Marcos 1 e 2; qualquer controlador adaptativo inspirado em ACI fica explicitamente adiado por depender de feedback incompleto de discordância S1/S2 (que não mede diretamente $\text{FPR}_{\text{e2e}}$).
   * **Separação física rigorosa (semântica real do fio CAN 2.0A):**
     * *Modo A (*Hard-Block* Estrito — Zero Exposição, sem Estágio 2 de 8 bytes):* injeta *Error Flag* já após `D4` (`FFE = 0`), abortando `D5..D7` no fio; reservado a `HARD_ANOMALY` ou IDs críticos calibrados com $\tau_{\text{hard}}$ ultra-conservador;
     * *Modo B (`Shadow-Verify` — Único modo fisicamente compatível com captura de `D5..D7` para o Estágio 2 em quadros inéditos):* permite a conclusão do 1º quadro ambíguo (sem `TEC += 8`) para auditar os 8 bytes completos e bloquear rajadas subsequentes via `Cache2_BLOCK_PREFIX` / `Cache2_BLOCK_FULL`, contabilizando explicitamente a **Exposição de Primeiro Quadro (`FFE`)**.
5. **TTL Monotônico Inteiro, Concorrência ISO C11 (Escritor Único) e *Backpressure* Uniforme:**
   * Expiração preguiçosa (*lazy*) com relógio monotônico inteiro (`uint64_t expires_ns`), `uses_left` e guarda unilateral *anti-replay* $\Delta t_{\min}[i]$.
   * Sincronização concorrente **livre de *data race* em ISO C11** sob **invariante de escritor único (`Thread 2` — *State Manager*)**: **SPSC Triple Buffering** (leitura $\mathcal{O}(1)$ sem laço de retentativa com atômicos *lock-free* `ATOMIC_CHAR_LOCK_FREE == 2` + cópia autoritativa privada no produtor) em `CanIdTemporalState` e `PerIdKVCache`, e **Seqlock sobre palavras `_Atomic uint32_t`** (Boehm, 2012) na `Cache 2`.
   * **Commit monotônico (`seq > last_committed_seq`)**, distância temporal efetiva $g_{\text{eff}} \in [1, g_{\max}]$ derivada exclusivamente de $\Delta t_i / \mu_{\Delta t, i}$ (`pending_s2_count` restrito a telemetria, nunca inflando tolerância), contador `late_s2_state_skips`, e fila limitada $Q_{\max}$ com política **Fail-Closed (`BLOCK`)** tanto na Fase B1 quanto em divergências da Fase B2.
6. **Quantização Controlada do `fast_iforest.c` e Filtro de ID em Dois Modos:**
   * Comparadores exatos em `uint8_t` nos nós internos + profundidades de folha em ponto fixo `Q8.8` sem `exp2()` em *runtime*, tratada como **aproximação numérica controlada** validada por teste em duas partes (paridade de ramos + erro máximo de quantização e *flip rate* na fronteira frente a `float64`).
   * Filtro rápido de `CAN ID` na arbitragem separando **Modo Provisionado** (*whitelist* estrita em bitmap de `256 B`) e **Modo Aberto (*Plug-and-Play*)** (IDs inéditos encaminhados como `SOFT_SUSPECT` ao detector global).

---

## 3. Eixo 2 — Contexto Temporal Causal e Plano de Execução Faseado (*Gated Milestones*)

A modelagem matemática detalhada encontra-se em `docs/v2_arquitetura_matematica.md`. Para evitar sobre-engenharia e isolar rigorosamente o ganho real de cada componente, **os Níveis 0 a 3 NÃO serão implementados simultaneamente**; cada marco só avança ao próximo mediante comprovação experimental (*gate* de validação):

| Marco / Fase | Escopo de Implementação | Critério de Aprovação (*Gate* para o Próximo Marco) |
| :--- | :--- | :--- |
| **Marco 1 — Fundação Corrigida + Níveis 0 e 1 *(CONCLUÍDO & APROVADO)*** | (1a) `iForest_5F` quantizado (`uint8_t` + `Q8.8`) + benchmark C em ns; (1b) Simulador CAN 2.0A `v2` (splits cronológicos + semântica física fiel sem oráculo pós-`D4`); (1c) 3 caches (`ALLOW` + `PENDING_SUFFIX_AUDIT`, `BLOCK_PREFIX`, `BLOCK_FULL` 75-bit) + topologia SPSC 3-threads em C11 (`-fsanitize=thread`) + fila $Q_{\max}$ *Fail-Closed* (Fases B1 e B2); (1d) **Nível 1** ($\Delta t_i$, `EMA`, derivada com $g_{\text{eff}} \le g_{\max}$, **Invariante Anti-*Latch-Up***) e calibração estática ponta a ponta (sem ACI). | **Aprovado:** `0/2,94M` divergências de ramo (`3,50×` menos RAM; `P99.9` de `41–42 µs`), `0` *data races* sob TSan/ASan (`Cache2` `P99 = 96–120 ns`; `Level 1` `P99 = 154 ns`, `14,3 KB`), ganho de `0%` $\to$ `96,6%–100%` em `Speedometer`, `OpelAstra_replay`, `DoS` e `Fuzzing Payload`, e queda de `22,3×` em `Bus-Off` benigno com a invariante anti-*latch-up* (`FPR_e2e = 0,999%` em `OpelAstra_benign_only`; `0,399%` em `Fuzzing`). |
| **Marco 2 — Dinâmica Intra-ID (Nível 2)** | Preditor causal autorregressivo **`AR(k=4)`** (`170` params/ID; `~57,8 KB` em `float32` / `~28,9 KB` em `int16` para 85 IDs) e variante não-linear `Micro-MLP` residual (`~213,9 KB` em `float32` / `~107 KB` em `int16` na cache **L2**, ou MLP compartilhada com *embedding* de ID `< 12 KB`). | Redução estatisticamente significativa de falsos positivos em manobras multimodais legítimas e aumento de *Recall* em ataques *in-range* graduais frente ao Marco 1, sem degradar a latência de cauda na L2. |
| **Marco 3 — Correlação Inter-ID (Nível 3, Hipótese Experimental)** | *ID-Triggered Cross-ID Micro-Attention* sobre `PerIdKVCache` (`M_max = 128` slots sem *eviction* para IDs conhecidos; $M_{\text{ctx}} \in \{32, 64, M_{\text{ativos}}\}$ selecionados offline em $\mathcal{D}_{\text{train}}$) com **snapshot causal (`slot.frame_seq < seq_t`)**, **expiração por idade máxima ($\Delta \tau \le T_{\max}$)**, ***fallback* determinístico para `valid_count == 0`** e viés contínuo $-\gamma_h \log(1 + \Delta \tau_{t,m}/\tau_0)$ (ablação contra FIFO-16). | Tratada como **hipótese experimental independente**: só integra a arquitetura final recomendada se provar ganho líquido relevante sobre os Marcos 1 e 2 em ataques *cross-ID* / *masquerade* sem exceder `T_code_budget`. Caso contrário, permanece documentada como estudo negativo/ablação. |

---

## 4. Eixo 3 — Protocolo Experimental, Modelo de Ameaças e Métricas (`v2.0`)

* **Splits estritamente cronológicos (zero vazamento temporal):** Treino, calibração de limiares ($\tau_{\text{hard}}, \tau_{\text{safe}}$) e teste em blocos temporais contíguos, eliminando o embaralhamento global de `utils.py` nos experimentos `v2.0` (alinhado a `can-sleuth` 2025 e `ARGUS` 2026).
* **Datasets e Modelo de Ameaças explícito:**
  * *Datasets:* `Car-Hacking` (fluxo cronológico bruto), `OpelAstra` e `RenaultClio` (`training.log`/`testing.log`, `replay.log`, `dosattack.log`, `suspension.log`), ataques sintéticos *in-range* físicos e avaliação futura no dataset **ROAD** (*masquerade* reais).
  * *Escopo e limites declarados do modelo de ameaças:* cobrir (a) injeção/fuzzing fora de distribuição, (b) *DoS* e *Replay* fora de cadência, (c) *spoofing* de sufixo com prefixo válido, e (d) *spoofing/masquerade in-cadence* (onde o atacante respeita $\Delta t_i$ nominal, invalidando guardas puramente temporais e exigindo consistência de payload dos Níveis 1–3). Limites residuais (ex.: *masquerade* no 1º quadro sob Modo B ou adulteração exclusiva de $D_5\dots D_7$ no 1º quadro antes da auditoria pós-EOF) serão reportados explicitamente.
* **Métricas separadas de prevenção, exposição, custo sistêmico e latência:**
  1. *Eficácia separada por regime operacional:* Taxa de **Prevenção Imediata Pré-EOF**, Taxa de **Prevenção de Rajada Subsequente**, **First-Frame Exposure (`FFE`)**, Precisão, *Recall* e `F1` sob desbalanceamento real;
  2. *Disponibilidade e impacto sistêmico CAN 2.0A:* Taxa de disrupção benigna global e no pior `CAN ID` vs. orçamento $\alpha$, pico de `TEC`, entradas em `Error Passive` e eventos de `Bus-Off` — documentando o rastreamento por `CAN ID` como *proxy* experimental e incluindo **análise de sensibilidade com agrupamento sintético de múltiplos `CAN IDs` por ECU física**;
  3. *Desempenho computacional auditável:* Pegada exata de memória (KB em L1/L2) e distribuição `P50`/`P95`/`P99`/`P99.9`/`Max` medida com **temporizadores em nanossegundos (`CLOCK_MONOTONIC_RAW` / ciclos de CPU)** sobre lotes repetidos (tratando estimativas analíticas sub-microssegundo como hipóteses a confirmar empiricamente).
