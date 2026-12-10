# Roadmap de Pesquisa e Evolução — CAN-IPS (Pós-v1.0)

**Branch:** `v2-research`  
**Base congelada (`v1.0`):** branch `main` (commit `c20022d` — entrega final da disciplina CIN0114, relatório IEEEtran de 15 páginas + replicação `Car-Hacking` e `Speedometer` + PoC 3-threads em C/Python com Dual-Cache e simulador cronológico CAN 2.0A).  
**Status atual:** Revisão bibliográfica estruturada pós-2021 (`docs/revisao_bibliografica_can_ips.md`) e especificação matemática/arquitetural revisada (`docs/v2_arquitetura_matematica.md`) consolidadas e auditadas; pronto para iniciar a execução faseada da `v2.0`.

## Questão Central de Pesquisa (`v2.0`)

> *"É possível incorporar contexto temporal causal e uma política calibrada de resposta graduada a um IPS ativo para CAN 2.0A, melhorando a detecção de ataques furtivos sem exceder a janela física de bloqueio pré-EOF e reduzindo a disrupção de tráfego legítimo e o risco de auto-indução de `Bus-Off`?"*

---

## 1. Separação de Versões e Gargalo Físico de Hardware

Para evitar misturar engenharia embarcada de captura em nível de bit com hipóteses científicas novas de detecção, a evolução do projeto divide-se em três marcos:

| Versão | Escopo Principal | Pré-requisito & Restrição Física |
| :--- | :--- | :--- |
| **`v1.0` (`main`)** | Replicação metodológica (`iForest` / `OCSVM`, `N = 1..8`, `DLC = 8`), generalização no *Prototype Speedometer*, análise estatística exploratória e PoC *Dual-Cache* em 3 *threads* com simulador cronológico CAN 2.0A. | Concluída e congelada. |
| **`v1.1` (Hardware / Port C puro)** | Portar Coordenador, filas e Cache 1/Cache 2 de Python para C puro (`pthreads` + tabelas estáticas + `Seqlock` + tick monotônico `uint64_t`) e validar a atuação pré-EOF em bancada real. | **Restrição crítica do `MCP2515`:** controladores SPI padrão (`MCP2515`) retêm os bits no *Message Assembly Buffer (MAB)* interno até o `EOF` antes de disparar interrupção em `RXB0`/`RXB1`, e não permitem leitura parcial do 5º byte em trânsito nem injeção arbitrária de 6 bits dominantes via SPI. A bancada física requer desserialização `CAN_RX` em nível de bit (*bit-unstuffing*) + *clamping* dominante direto em `CAN_TX` sobre o transceptor (`MCP2551`/`TJA1050`) via PIO (`RP2040`/`RP2350`), timer/GPIO de MCU dedicado ou *shim* CPLD/FPGA, descontando $T_{\text{rx\_decode}} + T_{\text{io/ipc}} + T_{\text{tx\_prop}} + T_{\text{os\_jitter}}$ do teto bruto de `86 µs`. |
| **`v2.0` (Ampliação Científica)** | Políticas de cache seguras ao sufixo e decisão graduada calibrada (`Eixo 1`), contexto temporal causal em complexidade progressiva (`Eixo 2`) e protocolo experimental estritamente cronológico com métricas de exposição e impacto sistêmico (`Eixo 3`). | Execução incremental por marcos (*gates* de validação) sobre `v2-research`. |

---

## 2. Eixo 1 — Caches Seguras ao Sufixo, Concorrência Determinística e Decisão Graduada

A partir do diagnóstico da PoC `v1.0` e da auditoria crítica de segurança/concorrência (`docs/v2_arquitetura_matematica.md`), o `Eixo 1` estabelece seis fundações obrigatórias:

1. **Capacidade fixa em TODAS as estruturas (Cache 1, `Cache2_ALLOW`, `Cache2_BLOCK` e fila do Estágio 2):**
   * Alocação estática contígua em C visando **previsibilidade de cauda (`P99`/`Max`), localidade em cache L1/L2 e resistência a exaustão de memória sob *Fuzzing*/*DoS*** (eliminando o crescimento a `11.659+` chaves observado na Cache 1 em Python).
2. **Particionamento da Cache 2 com Vinculação e Auditoria Pós-EOF de Sufixo (Correção Crítica de Segurança):**
   * Separar `Cache2_ALLOW` (protegendo o *working set* normal contra *cache thrashing*) de `Cache2_BLOCK` (dedicada a prefixos maliciosos recorrentes).
   * **Prevenção de *bypass* por sufixo adulterado:** `Cache2_ALLOW` indexa `(CAN_ID, D0..D4)` no 5º byte, mas armazena obrigatoriamente o sufixo aprovado `suffix_u24 = (D5, D6, D7)`. Ao fim do quadro (`EOF`), o coordenador executa uma **auditoria $\mathcal{O}(1)$ do sufixo recebido**: se $S_{\text{rx}} \ne S_{\text{aprov}}$, a entrada é revogada imediatamente e o quadro completo é despachado ao `Worker_Stage2`.
   * **Prevenção de falso bloqueio por prefixo compartilhado:** `Cache2_BLOCK` só armazena prefixos cujo próprio prefixo de 5 bytes foi reprovado pelo Estágio 1 e confirmado como anomalia pelo Estágio 2 (anomalias restritas ao sufixo $D_5\dots D_7$ nunca entram em `Cache2_BLOCK`).
3. **Estudo comparativo de políticas de substituição (*Eviction*):**
   * Comparar `FIFO`, `LRU`, `TinyLFU` e `4-Way Set-Associative + Clock` sob orçamentos fixos (`256`–`2048` *slots*).
4. **Decisão em Três Zonas + Calibração Empírica Cronológica de Risco:**
   * Substituir a binarização precoce por dois limiares ($\tau_{\text{hard}} < \tau_{\text{safe}}$) calibrados em bloco cronológico *held-out* sob orçamento explícito de **taxa de disrupção benigna por quadro $\alpha$** (monitorada globalmente e estratificada por `CAN ID`, com correção de Bonferroni $\alpha / m$ na fusão de $m$ detectores).
   * **Sem reivindicação *distribution-free* irrestrita:** como o tráfego CAN viola permutabilidade (*exchangeability*), tratamos os limiares como calibração empírica cronológica e avaliamos opcionalmente *Adaptive Conformal Inference (ACI)* sob mudança de regime.
   * **Separação semântica rigorosa na Zona Cinzenta ($\tau_{\text{hard}} \le s_1 < \tau_{\text{safe}}$):**
     * *Modo A (Bloqueio Estrito — Prevenção Imediata Pré-EOF):* bloqueia já no 1º quadro suspeito (`FFE = 0`), obrigatório para IDs críticos de atuação/comando, usando o Estágio 2 para impedir reincidência de `TEC += 8` caso seja falso positivo;
     * *Modo B (`Shadow-Verify` — Detecção no 1º Quadro + Prevenção de Rajada Subsequente):* permite a conclusão do 1º quadro ambíguo (auditando-o no Estágio 2 antes de qualquer *commit* de estado/cache) para poupar `TEC += 8` em transições benignas raras, contabilizando explicitamente a **Exposição de Primeiro Quadro (*First-Frame Exposure — FFE*)**.
5. **TTL Monotônico Inteiro, Ordenação Causal e *Backpressure* Determinístico:**
   * Expiração preguiçosa (*lazy*) com relógio monotônico inteiro (`uint64_t expires_ns`), contador de revalidação periódica `uses_left` e guarda *anti-replay* $\Delta t_{\min}[i]$.
   * Sincronização concorrente via **`Seqlock` (`seq_ver` par/ímpar)** com *fallback wait-free* para `iForest_5F`, **commit monotônico por `frame_seq`** (`seq > last_committed_seq`, impedindo corrupção temporal fora de ordem) e fila limitada $Q_{\max}$ no Estágio 2 com política **Fail-Closed (`BLOCK`)** sob saturação.
6. **Quantização Controlada do `fast_iforest.c` e Filtro de ID em Dois Modos:**
   * Comparadores exatos em `uint8_t` nos nós internos + profundidades de folha em ponto fixo `Q8.8` sem `exp2()` em *runtime*, tratada como **aproximação numérica controlada** validada por teste em duas partes (paridade de ramos + erro máximo de quantização e *flip rate* na fronteira frente a `float64`).
   * Filtro rápido de `CAN ID` na arbitragem separando **Modo Provisionado** (*whitelist* estrita em bitmap de `256 B`) e **Modo Aberto (*Plug-and-Play*)** (IDs inéditos encaminhados como `SOFT_SUSPECT` ao detector global).

---

## 3. Eixo 2 — Contexto Temporal Causal e Plano de Execução Faseado (*Gated Milestones*)

A modelagem matemática detalhada encontra-se em `docs/v2_arquitetura_matematica.md`. Para evitar sobre-engenharia e isolar rigorosamente o ganho real de cada componente, **os Níveis 0 a 3 NÃO serão implementados simultaneamente**; cada marco só avança ao próximo mediante comprovação experimental (*gate* de validação):

| Marco / Fase | Escopo de Implementação | Critério de Aprovação (*Gate* para o Próximo Marco) |
| :--- | :--- | :--- |
| **Marco 1 — Fundação Corrigida + Níveis 0 e 1** | `Cache2_ALLOW`/`BLOCK` com auditoria pós-EOF de sufixo, `Seqlock`, `frame_seq`, fila $Q_{\max}$ *Fail-Closed*, `iForest_5F` quantizado (`uint8_t` + `Q8.8`), **Nível 1** (estatísticas causais $\mathcal{O}(1)$ por ID: $\Delta t_i$, `EMA` e desvio padronizado $z_{i,b}$) e calibração empírica de 3 zonas (Modos A e B). | Paridade numérica controlada do Nível 0 (`flip rate` residual documentado), eliminação do *bypass* de sufixo, ganho claro sobre `v1.0` em *DoS*/*Replay*/*Spoofing* abrupto e cumprimento folgado do orçamento de código (`P99`/`Max` medidos em nanossegundos). |
| **Marco 2 — Dinâmica Intra-ID (Nível 2)** | Preditor causal autorregressivo `AR(k=3)` (`~57,8 KB` em `float32` / `~28,9 KB` em `int16` para 85 IDs) e variante não-linear `Micro-MLP` residual (`~213,9 KB` em `float32` / `~107 KB` em `int16` na cache **L2**, ou MLP compartilhada com *embedding* de ID `< 12 KB`). | Redução estatisticamente significativa de falsos positivos em manobras multimodais legítimas e aumento de *Recall* em ataques *in-range* graduais frente ao Marco 1, sem degradar a latência de cauda na L2. |
| **Marco 3 — Correlação Inter-ID (Nível 3, Hipótese Experimental)** | *ID-Triggered Cross-ID Micro-Attention* operando sobre **Tabela de Último Estado por ID Ativo (`PerIdKVCache`, até 64 IDs = `8 KB`)** + **viés contínuo de idade relativa** $-\gamma_h \log(1 + \Delta \tau_{t,m}/\tau_0)$ (corrigindo invariância à permutação e diluição por IDs rápidos, com ablação contra FIFO-16). | Tratada como **hipótese experimental independente**: só integra a arquitetura final recomendada se provar ganho líquido relevante sobre os Marcos 1 e 2 em ataques *cross-ID* / *masquerade* sem exceder `T_code_budget`. Caso contrário, permanece documentada como estudo negativo/ablação. |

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
