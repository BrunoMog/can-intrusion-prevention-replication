# Roadmap de Pesquisa e Evolução — CAN-IPS (Pós-v1.0)

**Branch:** `v2-research`  
**Base congelada (`v1.0`):** branch `main` (commit `c20022d` — entrega final da disciplina CIN0114, relatório IEEEtran de 15 páginas + replicação `Car-Hacking` e `Speedometer` + PoC 3-threads em C/Python com Dual-Cache e simulador cronológico CAN 2.0A).  
**Status atual:** Revisão bibliográfica formal pós-2021 (`docs/revisao_bibliografica_can_ips.md`) e especificação matemática/arquitetural completa (`docs/v2_arquitetura_matematica.md`, cobrindo Níveis 0–3, quantização inteira, `Dual-Cache` particionada causal e *ID-Triggered KV-Cached Cross-ID Micro-Attention*) consolidadas; pronto para iniciar os experimentos da `v2.0`.

---

## 1. Separação de Versões e Escopo

Para evitar misturar otimização de engenharia embarcada com hipóteses científicas novas, a evolução do projeto fica dividida em três marcos claros:

| Versão | Escopo Principal | Pré-requisito |
| :--- | :--- | :--- |
| **`v1.0` (`main`)** | Replicação metodológica (`iForest` / `OCSVM`, `N = 1..8`, `DLC = 8`), generalização no *Prototype Speedometer*, análise estatística exploratória e PoC *Dual-Cache* em 3 *threads* com simulador cronológico CAN 2.0A. | Concluída e congelada. |
| **`v1.1` (Hardware / Port C puro)** | Otimização de engenharia da **mesma arquitetura da `v1.0`**: portar Coordenador, filas e Cache 1/Cache 2 de Python para C puro (`pthreads` + tabelas estáticas limitadas + expiração preguiçosa via tick monotônico inteiro `uint64_t`) e medir latência real ponta a ponta (`P50`/`P95`/`P99`/`Max`, SPI `MCP2515`, `MCP2551`, arbitragem física). | Acesso a bancada física (ex.: Raspberry Pi 4 + controlador/transceptor CAN). |
| **`v2.0` (Ampliação Científica)** | Novas políticas de cache e decisão contínua (`Eixo 1`), incorporação de contexto temporal causal (`Eixo 2`, a ser revisitado após a revisão bibliográfica) e avaliação cronológica realista sem vazamento (`Eixo 3`). | Conclusão da revisão bibliográfica formal e desenho experimental. |

---

## 2. Eixo 1 — Desenho Detalhado de Caches e Políticas de Decisão (Consolidado na Discussão)

A partir das limitações diagnosticadas na PoC `v1.0` (dicionários Python sem teto de *slots*, varredura periódica linear, TTL fixo de `100 ms` sem distinção entre `ALLOW`/`BLOCK`, e binarização precoce do escore contínuo de `fast_iforest.c`), ficaram mapeadas as seguintes direções para investigação experimental:

1. **Limites rígidos em TODAS as caches (incluindo Cache 1):**
   * O objetivo principal não é economia de DRAM bruta (uma RPi 4 tem 4 GB), mas **localidade em cache L1/L2 da CPU, determinismo no pior caso (`P99`/`Max < 86 µs`) e resistência a negação de cache (*DoS* / *Fuzzing*)**.
   * Na `v1.0`, sob *Fuzzing*, a Cache 1 atingiu `11.659` entradas com TTL de `100 ms` (e `464.276` sem expiração independente). Na `v2.0`, todas as estruturas devem operar com capacidade fixa em arrays estáticos contíguos.
2. **Particionamento da Cache 2 (`Cache2_ALLOW` vs `Cache2_BLOCK`):**
   * Como ataques em operação real são eventos raros e de curta duração, separar `Cache2_ALLOW` (dedicada ao *working set* normal frequente) de `Cache2_BLOCK` (menor, com admissão filtrada opcional para rajadas repetitivas como *Spoofing*/*DoS*) impede que um *flood* de *Fuzzing* expulse entradas legítimas (*cache thrashing*).
3. **Estudo comparativo de políticas de substituição (*Eviction*):**
   * Avaliar `FIFO`, `LRU`, `LFU/TinyLFU` e `4-Way Set-Associative + Clock` sob orçamentos embarcados realistas (ex.: `256`–`2048` *slots*), medindo *hit rate*, *Bus-Off*, *FP inicial* e latência em C.
4. **Decisão em Três Zonas usando o escore contínuo + Calibração de Risco (*ARGUS*, 2026):**
   * Aproveitar o escore assinado já retornado por `iforest_decision_one` em `poc_ips/fast_iforest.c` (`score - offset`), substituindo o corte binário em `0` (e evitando o ajuste frágil de "`0%` FP" esticando IQR como em Liu *et al.*, 2025) por dois limiares ($\tau_{\text{hard}} < \tau_{\text{safe}}$) calibrados via **Split-Conformal / quantil empírico sob orçamento explícito de disrupção benigna $\alpha$**:
     * $s_1 \ge \tau_{\text{safe}}$: `ALLOW` síncrono imediato;
     * $\tau_{\text{hard}} \le s_1 < \tau_{\text{safe}}$ (**Zona Cinzenta / *Soft Suspect***): permite testar políticas híbridas (*Shadow-Verify* / confirmação pelo Estágio 2 ou política consciente de `TEC`) para ajustar a sensibilidade do Estágio 1 sem pagar o "pedágio do 1º erro" (`TEC += 8`) em transições legítimas contínuas (ex.: aceleração de RPM/velocidade);
     * $s_1 < \tau_{\text{hard}}$ (**Anomalia Severa / *Hard Anomaly***): bloqueio síncrono imediato (*Active Error Flag*).
5. **Revisão da semântica e implementação do `TTL`:**
   * Trocar timestamps em ponto flutuante e varreduras periódicas (`sweep_expired`) por **expiração preguiçosa (*lazy*) baseada em inteiros puros** (`uint64_t expires_us` monotônico, opcionalmente combinado a um contador inteiro `uses_left` de revalidação periódica por entrada — evitando TTL por contagem *global* de quadros, que seria acelerado artificialmente sob *DoS*).
   * Explorar **TTL assimétrico**: `ALLOW` mais longo acoplado a guarda temporal *anti-replay* ($\Delta t$ mínimo por `CAN_ID`), e `BLOCK` mais curto para vereditos marginais de `score2` (mitigando impacto de FPs residuais do Estágio 2).
6. **Otimizações de Engenharia Inspiradas na Revisão Bibliográfica (Liu *et al.* 2025, Jang *et al.* 2026, `SecCAN` 2025):**
   * **Quantização inteira / *fixed-point* do `fast_iforest.c`:** converter limiares das árvores de `double` para `uint8_t` (ou inteiro *fixed-point*) e eliminar `exp2()` no caminho crítico (comparando soma inteira de profundidades contra limiar pré-invertido), buscando ganhos expressivos de latência e viabilizando eventual execução até em MCUs econômicos (ex.: STM32/Cortex-M), além de reduzir a pegada de RAM/Flash.
   * **Pré-computação antecipada na chegada do `CAN ID` (*Branch-wise Precomputation*):** assim que os 11 bits do `CAN ID` completam a arbitragem (~`80+ µs` antes do 5º byte a `500 kbps`), consultar uma **Whitelist em bitmap de `256 bytes` na L1** (bloqueando IDs ilegais/inéditos em `< 1 µs` antes mesmo do byte 0), pré-carregar na L1 o ponteiro de estado $h_{i,t-1}$ daquele ID e já avaliar o intervalo $\Delta t_i$.

---

## 3. Eixo 2 — Dependências Temporais e Contexto Sequencial (Próximo Tópico de Discussão)

* **Motivação inicial registrada em `notes.txt`:** Detectar ataques que preservam valores individualmente válidos (ex.: *Replay*, *DoS* e *Spoofing* furtivo *in-range* como $D_2 \in [0, 28]$ em `0x05A0` ou salto brusco de RPM) sem inviabilizar a janela de `< 86 µs` do Estágio 1.
* **Panorama da literatura 2022–2026:** Todos os modelos temporais/furtivos relevantes (`DriveShield` 2025, `Koltai` 2024, `Deep Defence` QLSTM/QCAE 2026, `ARGUS` 2026, `MR-TCN` 2025) operam em janelas de `0,25 ms` a centenas de milissegundos — servindo como IDS ou IPS simulado, sem cumprir `< 86 µs` pré-EOF.
* **Restrições técnicas já mapeadas na discussão prévia:**
  * **Causalidade:** o estado histórico $h_{i, t-1}$ por `CAN_ID` só pode ser atualizado após quadros completos anteriores (nunca usando bytes $D_5\dots D_7$ do quadro atual $t$ antes do byte 5).
  * **Efeito de diluição do `IsolationForest`:** evidenciado no *Speedometer* (`99,12%` em `3F` $\to$ `90,88%` em `8F`); evitar injetar dezenas de *features* temporais diretamente no `iForest_5F`.
  * **Contaminação do histórico (*History Poisoning*):** atualizar estado temporal somente após aprovação (`ALLOW` com alta margem ou validação pelo Estágio 2).
  * **Limitação informacional dos últimos 3 bytes:** alterações restritas a $[D_5, D_6, D_7]$ permanecem indistinguíveis no instante do 5º byte.
* **Próxima ação neste eixo:** Receber e discutir as novas propostas do autor para modelar e explorar a sequência temporal dentro dessa janela física.

---

## 4. Eixo 3 — Protocolo Experimental e Métricas para `v2.0` (A Detalhar)

* **Particionamento cronológico obrigatório:** Abandonar o embaralhamento global (`rng.shuffle` de `utils.py`) em experimentos temporais, usando blocos temporais contíguos sem vazamento (alinhado às críticas de `can-sleuth` 2025 e `ARGUS` 2026).
* **Datasets reais já disponíveis no repositório + ataques sutis:** `datasets/DoS_dataset.csv`, `datasets/data/OpelAstra/` (`training.log` 70% / `testing.log` 30%, `replay.log`, `dosattack.log`, `suspension.log`) e `datasets/data/RenaultClio/`, complementados por ataques sintéticos controlados de **adulteração sutil de poucos bits / *spoofing in-range*** (inspirados no `Car-hacking-X` de Liu *et al.* 2025, porém respeitando limites físicos válidos) e avaliação futura no dataset **ROAD** (ataques *masquerade* reais).
* **Métricas orientadas ao domínio automotivo:** Substituir seleção por acurácia em validação 50/50 por métricas sensíveis ao desbalanceamento real e ao custo de `Bus-Off` (Precisão/F1 sob proporção real, taxa de disrupção benigna sob orçamento $\alpha$, pegada de memória em KB, latência P50/P95/P99/Max e número de eventos de *Bus-Off*).
