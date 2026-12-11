# Especificação Técnico-Científica e Matriz de Contratos — Marco 3 (`Nível 3: Cross-ID Micro-Attention`)

**Branch / Tag:** `main` (tag `v2.0`, originada na branch `v2-research`)  
**Status e rastreabilidade (`v2.0` congelada):**
* **Base pré-Marco 3 (M1/M2 auditados):** `b5f78c8` (`5/5` C11 `TSan/ASan`, `8/8` suítes Python, `D4Miss = D7Miss = 0` nos 94 runs dos Passos 1d e 2d).
* **Marco 3 implementado e auditado:** kernels C11 (`v2/csrc/level3_cross_id.{h,c}`), `6/6` C11 PASS sob `TSan`/`ASan/UBSan` (`v2/results/tsan_asan_report.json`), `9/9` suítes Python PASS (`T2–T11`, `v2/results/unit_tests_report.json`) e avaliação pareada completa de `110` execuções (`v2/results/step3d_marco3_eval.json`, regenerada sob `math.ceil()`).

**Objetivo deste documento:** Especificação *Contract-First* **congelada** do **Marco 3** — cobrindo evidência formalizada da Fase 0, separação estatística em 4 vias (`B1_fit / B1_es / B1_gate / B1_cal / Bloco 2 / Bloco 3`), treinamento 100% reproduzível, *layouts* C11 de escritor único, contratos de causalidade/imutabilidade/anti-*latch-up*, validação prévia do piso do Marco 2 (**Passo 3a**), injetores causais, avaliação pareada com IC 95% (por episódio e hierárquico), orçamento físico da Fase A, matriz TDD (`T1`–`T11`, incluindo `T6b` e `T8` bloqueante) e critérios objetivos do *Gate*.

---

## 1. Evidência Empírica da Fase 0 (*Go/No-Go*, Zero Vazamento)

Antes de especificar o Nível 3, executou-se uma sonda causal estritamente sobre o **Bloco 1 (Treino Normal)** dos 4 datasets já presentes no repositório (ajuste Ridge causal usando apenas IDs parceiros `id_j != id_i` nos 75% iniciais do Bloco 1 e avaliação *held-out* nos 25% finais do Bloco 1, sem nenhum acesso ao Bloco 2 ou Bloco 3).

**Definições matemáticas formais das métricas da Fase 0:**
* **`P99` (em unidades de byte `[0..255]`):** quantil 99% do erro absoluto de predição causal pura (*somente parceiros*) no trecho *held-out* do Bloco 1:

  ```math
  \text{P99}(i, b) = Q_{0.99}\Big(\big|y_{i,t,b} - \hat{y}^{\text{cross}}_{i,t,b}\big|\Big)
  ```

* **`Freeze-SNR` (adimensional):** razão entre o quantil 90% do resíduo sob congelamento sintético do sinal-alvo em seu valor inicial $`y_{i,t_0,b}`$ do trecho *held-out* (enquanto os parceiros evoluem naturalmente) e o piso de ruído normal `P99` (com piso numérico de `1,0` byte):

  ```math
  \text{Freeze-SNR}(i, b) = \frac{Q_{0.90}\Big(\big|y_{i,t_0,b} - \hat{y}^{\text{cross}}_{i,t,b}\big|\Big)}{\max\big(\text{P99}(i, b),\; 1{,}0\big)}
  ```

| Dataset (Bloco 1) | IDs Ativos (≥ 200) | Sinais Prefixos Dinâmicos | `R²_val` ≥ 0,70 | `R²_val` ≥ 0,70 e Freeze-SNR ≥ 1,5 | Clusters Físicos Inter-ID Observados (Multicadência) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`OpelAstra`** (`116,4 s`) | `42` | `35` | **`6`** | **`3`** | **Cluster A (redundante):** `0x0D3:D4` (`12,5 ms`) ↔ `0x0C9:D4` (`12,5 ms`), `0x1A1:D6`/`0x1C4:D5`/`0x1C3:D6` (`25 ms`, `r = +1,00`), `0x3D1:D1` (`100 ms`, `r = +0,70`): `R²_val = 1,000`, `P99 = 0,1–1,3` bytes, **Freeze-SNR `26,5×–35,0×`**.<br>**Cluster B (lei física não-idêntica, `exact_eq = 0%`):** `0x3F9:D3` (`250 ms`) ↔ `0x0C9:D1` (`12,5 ms`, `r = -0,95`), `0x3E9:D0/D4` (`100 ms`, `r = -0,87`), `0x1C5:D3` (`25 ms`, `r = -0,72`): `R²_val = 0,787`, `P99 = 17,8` bytes, **Freeze-SNR `2,36×`**; `0x3D1:D1` (`100 ms`) ↔ `0x2C3:D6` (`50 ms`, `r = +0,89`, `exact_eq = 0%`): `R²_val = 0,854`. |
| **`RenaultClio`** (`144,4 s`) | `16` | `22` | **`6`** | **`6`** | **Cluster multi-ECU (rodas/velocidade):** `0x354:D0` (`40 ms`), `0x29A:D0/D2/D4` (`20 ms`), `0x29C:D0/D2` (`20 ms`) acoplados entre si (`r = 0,998–1,000`) e com `0x648:D6` (`100 ms`, `r = -0,86`, `exact_eq = 0%`) e `0x1F6:D5` (`10 ms`, `r = +0,65`): `R²_val = 1,000`, `P99 = 0,8–1,2` bytes, **Freeze-SNR `24,0×–51,6×`**. |
| **`Car-Hacking`** (`140,2 s`) | `23` | `4` | `0` | `0` | Bytes variáveis majoritariamente ruidosos/LSBs (`active=False`) ou quase estacionários no Bloco 1 → controle de **não-regressão (`L3_calibrated = 0`)**. |
| **`Speedometer`** (`24,2 s`) | `8` | `2` | `0` | `0` | Bancada sintética sem acoplamento inter-ID → controle de **não-regressão (`L3_calibrated = 0`)**. |

**Conclusões de projeto derivadas da Fase 0:**
1. **Veredito *GO* multi-veículo:** dois veículos reais independentes (`OpelAstra` e `RenaultClio`, já presentes em `datasets/data/`) têm clusters físicos inter-ID reais com alta relação sinal-ruído.
2. **Habilitação seletiva obrigatória (`L3_calibrated` / `l3_active_mask`):** apenas uma fração dos IDs possui acoplamento inter-ID previsível (`6/35` no `OpelAstra`, `6/22` no `RenaultClio`, `0` em `Speedometer`/`Car-Hacking`); o Nível 3 **nunca** opera em IDs/bytes sem validação estatística rigorosa.
3. **Esparsidade natural de parceiros:** a mediana de IDs parceiros com $`|r| \ge 0{,}50`$ é de `6,0` (`RenaultClio`) a `9,5` (`OpelAstra`), justificando $`M_{\text{ctx}} \le 16`$ sobre a tabela física completa `PerIdKVCache` (`M_max = 128` slots, sem *eviction* para IDs conhecidos).

---

## 2. Particionamento Estatístico, Arquiteturas Comparadas e Treinamento Reproduzível

O Marco 3 investiga se a **consistência causal inter-ID** oferece ganho discriminativo real além dos níveis intra-ID, comparando **três variantes C11 controladas** sob o mesmo `PerIdKVCache`, mesma máscara causal e mesma política de ação, contra o piso consolidado do Marco 2 (`Marco2_AR4_i16_k2`):

1. **`L3_ATTN` (*Value-Calibrated Cross-ID Micro-Attention* sobre `PerIdKVCache`):** hipótese principal.
2. **`L3_ATTN_FIFO16` (Ablação de Memória Global FIFO-16):** mesma atenção, porém restrita aos últimos `16` quadros benignos globais do barramento (mede a degradação por *eviction* de parceiros lentos de `100–250 ms`).
3. **`L3_LINEAR` (*Cross-ID Sparse Linear / Ridge* sobre `PerIdKVCache`):** *baseline* simples e rápido de pesos fixos.

### 2.1 Separação Estrita entre Treino, Seleção de Modelo, Validação Estatística e Calibração (4 Vias, Zero Reutilização)

Sem alterar o particionamento global do projeto (`Bloco 1` ≤ `Bloco 2` ≤ `Bloco 3`), o **Bloco 1** é subdividido em **quatro partições cronológicas contíguas e disjuntas**:

| Partição | Fração Cronológica | Responsabilidade Exclusiva |
| :--- | :---: | :--- |
| **`B1_fit`** | `0% – 55%` do Bloco 1 | Estatísticas de normalização (`μ_m`, `s_m`), ranking inicial de parceiros `N_i` e ajuste dos pesos (`L3_ATTN`, `L3_LINEAR`). |
| **`B1_es`** | `55% – 70%` do Bloco 1 | *Early stopping* de `L3_ATTN`, escolha de `λ` Ridge, poda inicial de parceiros e re-poda Pass 1 → Pass 2 (nunca usada na validação estatística final!). |
| **`B1_gate`** | `70% – 90%` do Bloco 1 | **Tocada estritamente uma única vez** sobre o modelo congelado para `R²_gate`, teste de permutação circular em blocos (`B = 2.000`, deslocamento mínimo efetivo ≥ `5 s` auditado) e controle global **Benjamini-Hochberg FDR (`q = 0,01`)** que define `l3_active_mask`. |
| **`B1_cal`** | `90% – 100%` do Bloco 1 | Estimativa **independente** da escala robusta `σ_L3(i, b)` e dos quantis de resíduos `Q_B1_cal(R_L3)` (zero reutilização de `B1_es` ou `B1_gate`!). |
| **`Bloco 2`** | Bloco 2 (held-out) | Calibração cronológica final (`max(Q_B1_cal, Q_Bloco2)`) + guarda de estacionariedade. |
| **`Bloco 3`** | Bloco 3 (teste cego) | Avaliação cega pareada (intocado durante todo o treino, seleção, validação e calibração). |

**Critérios formais de seleção de parceiros e ativação de `l3_active_mask`:**
1. **Parceiros candidatos** $`\mathcal{N}_i`$ ($`|\mathcal{N}_i| \le M_{\text{ctx}} = 16`$, em `B1_fit` → `B1_es`):
   * Exclui estritamente o próprio ID (`partner_slot != slot_i`).
   * Exige fração de validade causal ($`\Delta\tau \le T_{\max}(m)`$) `≥ 80%` em `B1_fit`, com limite de frescor (`κ = 5`, `T_min = 100 ms`, `T_cap = 1000 ms`):

     ```math
     T_{\max}(m) = \min\Big(T_{\text{cap}},\; \max\big(T_{\min},\; \kappa \cdot \mu_{\Delta t, m}\big)\Big)
     ```

   * Seleciona os até `16` IDs parceiros distintos com maior $`\max_{b' \in \text{active}(m)} |r(x_{i,b}, x_{m,b'})| \ge 0{,}60`$ em `B1_fit`, aplicando **poda de parceiros não-estacionários estritamente em `B1_es`** ($`R^2_{\text{es}}(p) \ge 0{,}40`$) e **re-poda Pass 1 → Pass 2 estritamente em `B1_fit -> B1_es`** antes de tocar `B1_gate`.
2. **Controle global contra correlações espúrias por múltiplas comparações (uma única passagem em `B1_gate`):**
   * Para cada par candidato `(ID i, byte b)`, após congelar o modelo final, aplica-se em `B1_gate` o **teste de permutação circular em blocos (*circular block shift*)** via correlação cruzada circular exata em `O(n log n)`: `B = 2.000` deslocamentos circulares aleatórios determinísticos com deslocamento mínimo de `5,0 s` garantido por arredondamento para cima (`math.ceil`), registrando `effective_min_shift_s` e `min_shift_s_satisfied = (shift_frames <= n // 4) and (effective_min_shift_s >= 5.0)` no JSON de seleção (rejeitando qualquer byte onde `5,0 s` não seja estritamente atingido). *(Premissa declarada: `effective_min_shift_s = min_shift * dt_med_ns` assume cadência nominal aproximadamente regular dos IDs periódicos CAN; sob lacunas irregulares prolongadas, o deslocamento nominal em quadros pode diferir pontualmente do intervalo exato em relógio de parede.)*
   * Sobre o conjunto completo de todas as `M` hipóteses `(slot, byte)` testadas no veículo, aplica-se controle global **Benjamini-Hochberg FDR** (`q = 0,01`), registrando `p_block`, `bh_fdr_q_adj`, `bh_fdr_pass` e `n_hypotheses_tested`. *(Nota metodológica: hipóteses entre bytes/IDs de um mesmo barramento podem exibir dependência estatística, e a garantia teórica clássica do BH-FDR pressupõe independência ou dependência positiva PRDS; na prática, todos os sinais ativados atingiram o piso `p_block = 0,0005`, passando inclusive sob correção conservadora de Bonferroni `0,0005 * M < 0,01`.)*
3. **Ativação de `l3_active_mask` (estritamente em `B1_gate` + guarda de estacionariedade no `Bloco 2`, independente de `B1_es` e `B1_cal`):**
   * O bit `b ∈ {0..4}` de `l3_active_mask(i)` é ativado (`1`) **se e somente se**:

     ```math
     \begin{aligned}
     & R^2_{\text{gate}}(i, b) \ge 0{,}70 \;\land\; \text{min\_shift\_s\_satisfied} \;\land\; \text{BH-FDR}_{q=0{,}01}(i, b) \\
     & \land\; \text{span}_{\text{gate}}(i, b) \ge 10 \;\land\; Q_{0.99}^{\text{gate}}(|e|) \le 0{,}35 \cdot \text{span}_{\text{gate}}(i, b)
     \end{aligned}
     ```

     além do **guarda de estacionariedade no `Bloco 2`** (rejeitando bytes com deriva térmica/covariada monotônica onde $`Q_{0.95}^{\text{Bloco 2}}(|e|) > 0{,}35 \cdot \text{span}_{\text{gate}}`$ ou $`R^2_{\text{Bloco 2}} < 0{,}50`$ em trechos não-planos, sem jamais consultar o Bloco 3).
   * `L3_calibrated(i) = 1` se e somente se `l3_active_mask(i) != 0`.
4. **Escala robusta e limiares calibrados (estritamente em `B1_cal` e `Bloco 2`, piso alinhado ao Marco 2):**
   * Escala por byte (em `B1_cal`):

     ```math
     \sigma_{\text{L3}, i, b} = \max\Big(1{,}4826 \cdot \text{MAD}(|e_{\text{B1-cal}, i, b}|),\; 0{,}5 \cdot Q_{0.95}(|e_{\text{B1-cal}, i, b}|),\; 0{,}5\Big)
     ```

   * Escore padronizado no 5º byte (Fase B1, sobre o conjunto ativo $`\mathcal{A}_i \subseteq \{0..4\}`$ definido por `l3_active_mask(i)`, com `ε_L3 = 0,5`):

     ```math
     R_{\text{L3}}(i, t) = \max_{b \in \mathcal{A}_i} \frac{|x_{i,t,b} - \hat{x}^{\text{L3}}_{i,t,b}|}{\sigma_{\text{L3}, i, b} + \epsilon_{\text{L3}}}
     ```

   * Limiares finais (`SOFT_SUSPECT` $`\alpha_{\text{L3}} = 0{,}005`$, Estágio 2 $`\alpha_{\text{S2}} = 0{,}001`$):

     ```math
     \tau_{\text{L3,soft}}(i) = \max\Big(Q_{0.995}^{\text{B1-cal}}(R_{\text{L3}}),\; Q_{0.995}^{\text{Bloco 2}}(R_{\text{L3}}),\; 2{,}0\Big)
     ```

     ```math
     \tau_{\text{L3,S2}}(i) = \max\Big(Q_{0.999}^{\text{B1-cal}}(R_{\text{L3}}),\; Q_{0.999}^{\text{Bloco 2}}(R_{\text{L3}}),\; \tau_{\text{L3,soft}}(i)\Big)
     ```

### 2.2 Formulação e Treinamento Reproduzível da Variante Principal (`L3_ATTN`)

Para um ID-alvo calibrado `i` com até $`K_i \le M_{\text{ctx}} = 16`$ parceiros selecionados $`\{m_0, \dots, m_{K_i - 1}\}`$ e `H = 2` cabeças (`d_k = 8`):

1. **Pré-computação fora do caminho crítico (Thread 2, `Phase C`):**
   * Ao fazer *commit* benigno confirmado do parceiro `m`, a Thread 2 calcula o vetor normalizado e sua projeção de chave compartilhada, publicando ambos em `PerIdKvTripleBuf[m]`:

     ```math
     \begin{aligned}
     \tilde{x}_m &= \frac{x_m - \mu_m}{\max(s_m,\; 1{,}0)} \in \mathbb{R}^8 \\
     k_m &= W_{K,\text{shared}}\,\tilde{x}_m + b_{K,\text{shared}} \in \mathbb{R}^{16}
     \end{aligned}
     ```

2. **Inferência na Fase A (`Thread 1`, janela `ID+DLC -> D4`, orçamento `60 µs`):**
   * Para cada parceiro $`p \in \{0, \dots, K_i - 1\}`$ (slot `m = partner_slot[i][p]`):
     * Lê o *snapshot* *lock-free* de `PerIdKvTripleBuf[m]`, `suspect_masked[m]` (`acquire`) e `t1_local_suspect_until_ns[m]` (buffer privado da Thread 1).
     * Avalia a máscara causal e de integridade:

       ```math
       \begin{aligned}
       \text{mask}(p) &= \big(\text{valid}_m = 1 \;\land\; \text{suspect\_masked}_m = 0 \;\land\; t_{\text{now}} > \text{t1\_local\_suspect\_until}_m\big) \\
                      &\quad \land\; \big(\text{slot}_m.\text{frame\_seq} < \text{seq}_t \;\land\; 0 \le \Delta\tau_{t,m} \le T_{\max}(m)\big)
       \end{aligned}
       ```

     * Se `valid_count == 0`: **NÃO executa `softmax`** (zero risco de `NaN`/`0/0`); retorna `L3_available = 0` e a decisão recai exclusivamente sobre os Níveis `0 + 1 + 2`.
   * Para cada cabeça `h ∈ {0, 1}` e parceiro válido `p` (com `τ_0 = 10 ms` e $`\gamma_{i,h} = \text{softplus}(\tilde{\gamma}_{i,h}) \ge 0`$):

     ```math
     e_{i,h,p} = \frac{q_{i,h}^\top k_{m,h}}{\sqrt{d_k}} + a_{i,h,p} - \gamma_{i,h} \cdot \log\left(1 + \frac{\Delta\tau_{t,m}}{\tau_0}\right)
     ```

     ```math
     \begin{aligned}
     \alpha_{i,h,p} &= \frac{\exp(e_{i,h,p} - e_{\max})}{\sum_{p' : \text{mask}(p')} \exp(e_{i,h,p'} - e_{\max})} \\
     v_{i,p} &= W_{V,i,p}\,\tilde{x}_m + b_{V,i,p} \in \mathbb{R}^5
     \end{aligned}
     ```

   * Agregação entre cabeças com peso por byte $`g_{i,b} = \sigma(\theta_{i,b}) \in (0, 1)`$:

     ```math
     \hat{x}^{\text{L3}}_{i,t,b} = g_{i,b} \sum_{p} \alpha_{i,0,p}\, v_{i,p,b} + (1 - g_{i,b}) \sum_{p} \alpha_{i,1,p}\, v_{i,p,b}
     ```

3. **Especificação Completa e Reproduzível do Treinamento (NumPy puro, determinístico):**
   * **Semente única:** `rng = np.random.default_rng(42)` em todas as inicializações, embaralhamentos de mini-batches e máscaras de dropout.
   * **Inicialização exata:**
     * **Projeções de valor:** $`W_{V,i,p} \in \mathbb{R}^{5 \times 8}`$ e $`b_{V,i,p} \in \mathbb{R}^5`$ inicializados pela solução fechada Ridge (`λ_init = 10,0`) por parceiro individual `p` sobre amostras válidas de `B1_fit`.
     * **Chaves e consultas:** $`W_{K,\text{shared}} \in \mathbb{R}^{16 \times 8} \sim \mathcal{N}(0, 0{,}1^2)`$, $`b_{K,\text{shared}} = \mathbf{0}`$ e $`q_{i,h} \in \mathbb{R}^{8} \sim \mathcal{N}(0, 0{,}1^2)`$.
     * **Vieses estruturais, *gate* e decaimento:** $`a_{i,h,p} = -0{,}5\log(\text{nMSE}_{i,p} + 0{,}02)`$ (centralizado pelo máximo em `B1_fit`), `θ_{i,b} = 0` (`g_{i,b} = 0,5`) e `γ̃_{i,h} = -1,0` ($`\gamma_{i,h} = \log(1 + e^{-1}) \approx 0{,}3133 > 0`$).
   * **Função objetivo (agregação balanceada entre IDs e bytes ativos):**
     * Seja $`B_i \subseteq \{0..4\}`$ o conjunto de bytes candidatos (`SMOOTH`/`WRAP` com `span >= 10, std >= 2` em `B1_fit`) e $`\sigma_{0,i,b} = \max(\text{std}_{\text{B1-fit}}(x_{i,b}), 1{,}0)`$.
     * Para cada mini-batch $`S_i`$ do ID `i`:

       ```math
       \begin{aligned}
       \mathcal{L}_i(\Theta) &= \frac{1}{|S_i|} \sum_{t \in S_i} \frac{1}{|B_i|} \sum_{b \in B_i} \left(\frac{\hat{x}^{\text{L3}}_{i,t,b} - x_{i,t,b}}{\sigma_{0,i,b}}\right)^2 \\
                             &\quad + \lambda_{L2} \big(\|W_{K,\text{shared}}\|_F^2 + \|q_i\|_F^2 + \|W_{V,i}\|_F^2\big)
       \end{aligned}
       ```

     * A perda global por época é a média uniforme sobre os IDs candidatos: $`\mathcal{L} = \frac{1}{|\mathcal{I}|}\sum_{i \in \mathcal{I}} \mathcal{L}_i`$ (evitando que IDs de `12,5 ms` dominem IDs de `250 ms` no gradiente de $`W_{K,\text{shared}}`$!).
   * **Otimizador Adam e parada antecipada:**
     * `lr = 3e-3`, `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`, `lambda_L2 = 1e-4`, `batch_size = 256` por ID, `max_epochs = 60`, `early_stopping_patience = 8` monitorando $`\mathcal{L}_{\text{B1-es}}`$ (restaurando o melhor checkpoint de `B1_es`, sem jamais tocar `B1_gate`).
   * **Restrição** $`\gamma_{i,h} \ge 0`$: otimiza-se $`\tilde{\gamma}_{i,h} \in \mathbb{R}`$ irrestrito; na inferência e no gradiente utiliza-se $`\gamma_{i,h} = \text{softplus}(\tilde{\gamma}_{i,h}) = \log(1 + e^{\tilde{\gamma}_{i,h}})`$, garantindo monotonicidade de decaimento com a idade $`\Delta\tau_{t,m}`$.
   * **Mecânica exata do *Partner Dropout* (`p_drop = 0.15`):**
     * Aplicado **somente** durante os passos de treino em `B1_fit` (desligado em `B1_es`, `B1_gate`, `B1_cal`, Bloco 2 e Bloco 3).
     * Amostrado **independentemente por `(amostra, parceiro)` e reamostrado a cada época** (`drop ~ Bernoulli(0.15)`).
     * **Guarda de sobrevida:** se em uma amostra todos os parceiros originalmente válidos forem sorteados para descarte, reativa-se uniformemente ao acaso exatamente `1` parceiro originalmente válido (impedindo perda indefinida durante o treino).
     * Parceiros descartados recebem $`e_{i,h,p} = -\infty`$ antes do `softmax`, de modo que a renormalização $`\sum_p \alpha_{i,h,p} = 1`$ ocorre automaticamente sobre os parceiros remanescentes.
4. **Contabilização completa do custo da Fase A (critério = medição real em C):**
   * O tempo medido em C via `CLOCK_MONOTONIC_RAW` envolvendo integralmente `level3_eval_phase_a()` inclui **todos** os componentes do caminho crítico: (i) até 16 leituras de `PerIdKvTripleBuf` (cargas atômicas `acquire` de `ready_idx` e atualização de `read_idx`), (ii) até 16 cargas atômicas `acquire` de `suspect_masked` e comparação contra `t1_local_suspect_until_ns`, (iii) verificações de causalidade (`frame_seq < seq_t`) e idade (`0 <= age <= T_max[m]`), (iv) produtos escalares `q · k`, chamadas `log1pf` e `expf` + normalização `softmax`, (v) projeções de valor `W_V * x_norm + b_V` para os parceiros válidos e (vi) combinação final entre cabeças.
   * A aprovação temporal depende **exclusivamente da medição real em C (`P50/P95/P99/P99.9/Max`)**, nunca de estimativas analíticas de FLOPs.

### 2.3 Variantes Comparativas (`L3_ATTN_FIFO16` e `L3_LINEAR`)

* **`L3_ATTN_FIFO16`:** usa exatamente os mesmos pesos treinados de `L3_ATTN`, porém consulta um anel global FIFO-16 dos últimos `16` quadros benignos confirmados no barramento (se $`m \in \mathcal{N}_i`$ foi expulso do FIFO-16 por IDs mais rápidos, entra como `mask(p) = 0`).
* **`L3_LINEAR` (*Baseline* Esparso Linear / Ridge):** lê os mesmos $`K_i \le 16`$ parceiros de `PerIdKVCache` sob a mesma máscara causal (`frame_seq < seq_t`, `age <= T_max`, `!suspect_masked`, fallback em `valid_count == 0`), concatenando $`\tilde{x}_{m_p} \in \mathbb{R}^8`$ (substituindo por `0.0` = média do Bloco 1 se um parceiro específico expirar) e aplicando $`\hat{x}^{\text{lin}}_{i,t} = W_{\text{lin},i}\,\tilde{X}_{\mathcal{N}_i} + b_{\text{lin},i} \in \mathbb{R}^5`$, com `λ ∈ {0,1, 1, 10, 100, 1000}` selecionado por byte estritamente em `B1_es` (e ativação validada uma única vez em `B1_gate`).

---

## 3. Arquitetura C11, Contratos de Concorrência, Memória e Tempo Real

### 3.1 Propagação Integral de `src_mask` (`uint8_t` → `uint16_t`)

Para suportar o 9º bit de origem (`IPS_SRC_R_L3`) sem truncamento silencioso em nenhuma fronteira C/Python:
```c
#define IPS_SRC_R_L3  (1u << 8)
```
**Inventário completo de atualização obrigatória para `uint16_t`:**
1. `v2/csrc/ips_caches_c11.h`:
   * Assinatura `ips_c11_may_admit_block_prefix(uint16_t src_mask)` incluindo `IPS_SRC_R_L3` no conjunto `forbid`;
   * Campos `uint16_t src_mask;` em `IpsEventT1ToT2`, `IpsStage2Job` e `IpsStage2Verdict` (reajustando *padding* explícito).
2. `v2/csrc/test_c11_tsan.c`: atualização dos casts e testes de contrato C11 incluindo `IPS_SRC_R_L3` e `(IPS_SRC_L0_STATIC | IPS_SRC_R_L3) -> 0`.
3. `v2/ips_caches.py`: atualização de `ctypes` para `ctypes.c_uint16` no wrapper de `ips_c11_may_admit_block_prefix` e exportação da constante `SRC_R_L3 = 1 << 8`.
4. `v2/level1_temporal.py`, `v2/level2_policy.py` e nova `v2/level3_policy.py`: propagação de `SRC_R_L3` no bitmask Python `int` e proibição explícita em `Cache2_BLOCK_PREFIX` e `Cache2_BLOCK_FULL`.

### 3.2 Estruturas C11 Lock-Free e Contrato de Escritor Único (`v2/csrc/level3_cross_id.h`)

```c
#define L3_MAX_PARTNERS   16u
#define L3_ATTN_HEADS     2u
#define L3_ATTN_DK        8u
#define L3_KEY_DIM        (L3_ATTN_HEADS * L3_ATTN_DK) /* 16 */
#define L3_OUT_DIM        5u
#define L3_FIFO_CAP       16u

#define L3_VAR_ATTN       0u
#define L3_VAR_ATTN_FIFO  1u
#define L3_VAR_LINEAR     2u

/* Snapshot causal de um slot no PerIdKVCache (escritor único: Thread 2) */
typedef struct {
    uint64_t frame_seq;            /* estritamente monotônico: seq > last_committed_seq */
    uint64_t ts_ns;                /* timestamp do quadro benigno confirmado */
    float    x_norm[8];            /* payload normalizado via stats de B1_fit */
    float    k_proj[L3_KEY_DIM];   /* chave pré-computada W_K * x_norm + b_K */
    uint8_t  valid;                /* 1 após primeiro commit benigno */
    uint8_t  _pad[7];
} PerIdKvEntry; /* 120 bytes */

typedef struct {
    PerIdKvEntry    buf[3];        /* 360 bytes */
    _Atomic uint8_t ready_idx;     /* bits [1:0]=idx publicado, bit 7=NEW_DATA */
    uint8_t         write_idx;     /* exclusivo Thread 2 */
    uint8_t         read_idx;      /* exclusivo Thread 1 */
    uint8_t         _pad[5];
} PerIdKvTripleBuf; /* 368 bytes -> 128 slots = 47.1 KB */

/* Snapshot causal imutável anexado ao job do Estágio 2 (zero leitura posterior de KV!) */
typedef struct {
    uint64_t frame_seq;
    uint16_t can_id;
    uint8_t  l3_available;
    uint8_t  valid_partners_count;
    float    pred_l3[L3_OUT_DIM];
    float    r_l3_prefix;
} L3CausalSnapshot; /* 36 bytes */
```

* **Contrato estrito de escritor único em `suspect_masked` (isolamento de culpa):**
  * **Estado compartilhado `_Atomic uint8_t suspect_masked[128]` (`ATOMIC_CHAR_LOCK_FREE == 2`):**
    * **Thread 2 é a ÚNICA escritora** (`memory_order_release`); **Thread 1 é exclusivamente leitora** (`memory_order_acquire`).
    * Ao consumir `IPS_EVT_SOFT_SUSPECT` com `(src_mask & (IPS_SRC_R_L2 | IPS_SRC_R_L3)) != 0` ou ao armar o guarda Cross-ID para `slot`, a Thread 2 grava `suspect_masked[slot] = 1` (`release`).
    * Ao concluir um veredito benigno do Estágio 2 (com *commit* benigno confirmado de `slot` sem guarda ativo) ou ao expirar o TTL do guarda sem nova suspeita, a Thread 2 grava `suspect_masked[slot] = 0` (`release`).
  * **Cobertura da micro-janela T1 → T2 (sem múltiplos escritores):**
    * Exatamente no padrão de `T1LocalQuarantine` (Marco 1), a Thread 1 mantém o array local privado `uint64_t t1_local_suspect_until_ns[128]` (`1 KiB`, **nunca acessado por Thread 2 ou Thread 3**).
    * No instante em que a Thread 1 gera `SOFT_SUSPECT` por `L2`/`L3` no slot `s`, grava localmente `t1_local_suspect_until_ns[s] = ts_ns + 2_000_000` (`2 ms`, cobrindo a latência do anel T1 → T2 até a Thread 2 publicar `suspect_masked[s] = 1`). Se o próximo quadro daquele ID passar limpo em `ALLOW`, a Thread 1 zera `t1_local_suspect_until_ns[s] = 0`.
    * Na Fase A de qualquer outro ID, o parceiro `m` é mascarado se `atomic_load_explicit(&suspect_masked[m], acquire) != 0 || t_now <= t1_local_suspect_until_ns[m]`.
    * Resultado: **escritor único preservado**, **zero janela de corrida T1 → T2**, e **recuperação determinística** quando uma suspeita isolada não é confirmada pelo Estágio 2 (validado pelo teste **T6b**).

* **Contrato de Imutabilidade do `L3CausalSnapshot` no Estágio 2:**
  * **Dados capturados no despacho (Thread 1 → fila `Q_max`):** exatamente os 6 campos de `L3CausalSnapshot` (`frame_seq`, `can_id`, `l3_available`, `valid_partners_count`, `pred_l3[5]`, `r_l3_prefix`).
  * **Parâmetros estáticos somente-leitura consultáveis pelo Estágio 2:** `l3_active_mask`, `sigma_l3[5]`, `tau_l3_soft`, `tau_l3_s2`, `mu_dt_ns` (congelados após calibração offline).
  * **Proibição explícita:** `Worker_Stage2` está **estritamente proibido** de consultar `PerIdKVCache`, `PerIdKvTripleBuf`, `L3Fifo16Ring` ou `suspect_masked` durante `eval_one()`. Todo veredito Cross-ID do Estágio 2 depende exclusivamente do `L3CausalSnapshot` imutável daquele `frame_seq` (verificado pelo teste bloqueante **T8**).

* **Orçamento exato de memória C (`python_runtime_excluded = true`):**
  * `PerIdKvTripleBuf[128]`: `46,0 KiB` (`47.104 B`)
  * `suspect_masked[128]` + `t1_local_suspect_until_ns[128]` + `l3_slot_map[128]`: `1,4 KiB`
  * Pesos compactos alocados apenas para `num_calibrated` IDs via `l3_slot_map`: `~3,1 KiB/ID` (`L3_ATTN`) ou `~2,6 KiB/ID` (`L3_LINEAR`) → `~19 KiB` no `OpelAstra` (`6` IDs) e `~19 KiB` no `RenaultClio` (`6` IDs).
  * **Total C RT adicional estimado:** `~68–75 KiB` (mantendo `rt_path_c_bytes` total `L0+L1+Caches+L2+L3 < 500 KiB`).

### 3.3 Extensão Física do Simulador (`v2/sim_can_v2.py`)

* Novo parâmetro `code_budget_phase_a_ns: int = 60_000` (`60 µs` na janela `ID+DLC -> D4` de `80 µs`, preservando `20 µs` de margem de *jitter*/hardware).
* Se `a_out.exec_ns > cfg.code_budget_phase_a_ns`: incrementa `deadline_misses_phase_a += 1` e **soma fisicamente o excesso `overflow_ns = a_out.exec_ns - cfg.code_budget_phase_a_ns` em `b1_out.exec_ns`** antes da checagem de `cfg.code_budget_d4_ns`.
* Políticas dos Marcos 1/2 retornam `exec_ns = 0` em `on_phase_a`, preservando 100% de bit-compatibilidade.

---

## 4. Política de Ação, Histerese Adaptativa à Cadência e Anti-*Latch-Up*

1. **Fase A (`on_phase_a`):** se `L3_calibrated(cid) == 1`, executa `level3_eval_phase_a()` em C (amostrador real `CLOCK_MONOTONIC_RAW` por variante) e grava `(l3_available, pred_l3[5], valid_partners)` no estado privado da Thread 1.
2. **Fase B1 (`on_phase_b1`, após `D4`):**
   * Calcula `R_L3` em C (`O(1)`) sobre `l3_active_mask`.
   * **Anti-*Latch-Up* absoluto:** `R_L3 > tau_L3_soft` **nunca** dispara `BLOCK_D4` no 1º quadro.
   * **Guarda de Suporte Mínimo de Parceiros (`valid_partners_count >= 2`, *Anti-Empate 1-contra-1*):** tanto a sinalização de `SOFT_SUSPECT` (`SRC_R_L3`) / `suspect_masked` na Fase B1 quanto a confirmação `S2_L3_CROSSID` e o bloqueio `L3_CROSSID_GUARD_BLOCK` exigem **pelo menos `2` parceiros válidos simultaneamente frescos** (`min_valid_partners = 2`). Em um empate `1-contra-1` (`valid_partners_count == 1`), a divergência é contabilizada apenas em telemetria (`l3_low_support_suppressed` / `S2_L3_INSUFFICIENT_SUPPORT`) sem mascarar nem derrubar parceiros saudáveis. *(Nota de escopo: trata-se de um requisito mínimo de disponibilidade de contexto para evitar inversão de culpa em empates `1-vs-1`, **não** de concordância/tolerância bizantina formal entre ECUs independentes.)*
   * **Guarda temporário com *gating* ao vivo e escritor único estrito da Thread 2:** a tabela `_id_l3_guard_until_ns` (versionada por `_id_l3_guard_gen`) é escrita **exclusivamente pela Thread 2** (`advance_time`). Na Fase B1, a Thread 1 apenas lê o estado publicado; se o guarda está ativo **E** o quadro atual ainda viola `R_L3 > tau_L3_soft` com suporte mínimo (`valid_partners_count >= 2`), dispara **`BLOCK_D4`** (`reason = "L3_CROSSID_GUARD_BLOCK"`) enfileirando um evento `REFRESH` T1→T2. No primeiro quadro benigno coerente (`R_L3 <= tau_L3_soft`), a Thread 1 suprime imediatamente o guarda em seu mapa privado `_t1_guard_healed_gen`, libera com **`ALLOW`** e envia um evento `HEAL` T1→T2 (autorrecuperação instantânea, zero *latch-up*, sem mutar estado da Thread 2). *(Nota de escopo: no simulador sequencial Python, essa fila é modelada como `List` Python; o transporte concorrente real via anel SPSC C11 limitado pertence à integração completa do daemon `v1.1`.)*
   * Caso contrário (`R_L3 > tau_L3_soft` sem guarda), encaminha como **`SOFT_SUSPECT`** com `src_mask |= SRC_R_L3`, anexando o `L3CausalSnapshot` imutável ao job da fila `Q_max`.
3. **Confirmação no Estágio 2 ortogonal e com janela adaptativa à cadência (evita sombreamento e expiração em IDs de `250 ms`!):**
   * O Estágio 2 executa `iForest_8B` + envelope + `AR8` **e, de forma ortogonal** (sempre que `SRC_R_L3` estiver ativo e não for `SRC_SHADOW_ADMIT`, mesmo quando o caminho estático/AR8 já tiver sinalizado `is_anom == 1` em outro byte não relacionado), executa o confirmador causal Cross-ID usando exclusivamente `L3CausalSnapshot`: se `l3_available == 1`, `valid_partners_count >= 2` e `r_l3_prefix > tau_l3_s2` (ou `r_l3_prefix > tau_l3_soft` sob confirmação `k_confirm = 2`), confirma `S2_L3_CROSSID` e contabiliza para o guarda Cross-ID sem jamais popular `Cache2_BLOCK_PREFIX` ou `Cache2_BLOCK_FULL` (`T5`).
   * **Janela dedicada de confirmação `k_confirm = 2` (substituindo a janela fixa do Marco 2 para o contador `_id_l3_confirm`):**

     ```math
     \text{confirm\_window\_l3}(i) = \text{clip}\big(3{,}0 \cdot \mu_{\Delta t, i},\; 150\,\text{ms},\; 1000\,\text{ms}\big)
     ```

     *(Ex.: `150 ms` para `0x0C9` `12,5 ms` e `0x354` `40 ms`; `750 ms` para `0x3F9` `250 ms`, garantindo que 2 quadros consecutivos suspeitos atinjam `k_confirm = 2` em qualquer cadência!)*
   * Ao atingir `k_confirm = 2` (somente para suspeitas da Fase B1 com `SRC_R_L3`, nunca `SRC_SHADOW_ADMIT`):
     * **NUNCA** insere em `Cache2_BLOCK_PREFIX` nem em `Cache2_BLOCK_FULL`;
     * Arma o guarda temporário por ID com TTL adaptativo à cadência:

       ```math
       \text{TTL}_{\text{L3\_guard}}(i) = \text{clip}\big(2{,}5 \cdot \mu_{\Delta t, i},\; 100\,\text{ms},\; 650\,\text{ms}\big)
       ```

       *(Piso de `100 ms` ≥ 2× o cooldown de `Bus-Off` de `50 ms` no CAN 2.0A, impedindo que o guarda expire durante a recuperação da ECU atacante sem risco de latch-up graças à autorrecuperação imediata quando `R_L3 <= tau_L3_soft`.)*
4. **Atualização do `PerIdKVCache`:** estritamente em `_commit_benign_state` (quadros benignos confirmados, adiamento de `SRC_SHADOW_ADMIT`, monotonicidade estrita `seq > last_committed_seq`), atualizando `PerIdKvTripleBuf[slot]` e permitindo à Thread 2 limpar `suspect_masked[slot] = 0`.

---

## 5. Validação Prévia do Piso (Passo 3a) e Suíte Experimental Multi-Veículo

### 5.1 Passo 3a Obrigatório — Demonstração de Escape ao Marco 2 (Contra Resultados Artificiais)

**Antes de avaliar qualquer modelo do Nível 3**, todos os 4 injetores *Cross-ID* abaixo serão executados **exclusivamente sob `Marco2_AR4_i16_k2`** em `OpelAstra` e `RenaultClio`, gerando `v2/results/step3a_cross_id_baseline.json`:
* Registra-se a prevenção obtida por `Marco2_AR4_i16_k2` estratificada por **veículo, alvo, byte e episódio individual**.
* **Regra de isolamento:** apenas ataques/alvos em que `Marco2_AR4_i16_k2` comprova baixa prevenção (ex.: `< 25%` ou falha estrutural em regimes suaves/estacionários) compõem o conjunto principal de prova de ganho do Nível 3; casos em que o próprio `AR4` já detecta (ex.: descontinuidade inicial de um congelamento durante rampa brusca) são documentados separadamente e **nunca** creditados artificialmente ao Marco 3.

### 5.2 Especificação Causal dos 4 Injetores *Cross-ID* (Até `10` Bursts Independentes por Alvo)

Todos os injetores atuam sobre o **Bloco 3 (Teste Cego)** com ECU atacante separada (`separate_attacker_ecu = True`), preservam rigorosamente a cadência nominal `μ_dt` e os limites `[min, max]` do Bloco 1, e selecionam **até `10` bursts independentes espaçados por ≥ `500 ms`** (reportando o `N_bursts` exato disponível em cada traço e os resultados por episódio):

1. **`Plateau-Freeze Masquerade` (`inject_cross_id_plateau_freeze`):**
   * Congela **estritamente 1 byte de prefixo** (`0x0C9:D4`, `0x3F9:D3` no `OpelAstra`; `0x354:D0`, `0x29A:D0` no `RenaultClio`) no exato último valor benigno anterior ao início do burst durante `1,5–2,5 s`, preferencialmente em pontos de transição suave onde a velocidade local inicial é baixa (`|dx| <= 1` no quadro anterior, minimizando degrau inicial) enquanto o veículo acelera/desacelera nos segundos seguintes.
2. **`Sub-Threshold Slow-Drift Masquerade` (`inject_cross_id_slow_drift`, estritamente causal):**
   * Deriva **estritamente 1 byte de prefixo** em passos suaves de `±1` byte a cada `2–3` quadros (abaixo de `τ_L2_soft` do `AR4`), limitado ao intervalo `[min, max]` do Bloco 1.
   * **Causalidade explícita do adversário:** a direção de deriva é escolhida **exclusivamente a partir do histórico passado disponível até o instante `t_0` do início do burst** (`dir = -sign(x[t_0 - 1] - x[t_0 - 4])`, com fallback determinístico `+1` se a janela passada for plana, ou `+1`/`-1` em direção oposta à extremidade mais próxima do intervalo `[min, max]`) — **zero consulta a valores futuros da série**.
3. **`Cross-ID Contradictory Replay` (`inject_cross_id_contradictory_replay`, estritamente 1 byte-alvo):**
   * Substitui **estritamente o 1 byte-alvo** (preservando os demais 7 bytes do quadro intactos para isolar o efeito Cross-ID de artefatos intra-ID do `AR4`/`iForest_8B`) por um trecho suave real de outro regime de condução do mesmo ID, aplicando uma **rampa linear suave de `3` quadros na entrada** para eliminar salto de fronteira intra-ID.
4. **`Partner-Silence / Suspension Stress Test` (`inject_partner_silence_stress`):**
   * **Modo 4a (Benigno + Queda de Parceiro):** silencia o parceiro principal (`0x0D3` no `OpelAstra`; `0x29A` no `RenaultClio`) em janelas de `2 s` durante tráfego benigno puro (mais uma janela de silêncio global testando `valid_count == 0`).
   * **Modo 4b (Ataque + Queda de Parceiro):** silencia o parceiro principal (`0x0D3` / `0x29A`) simultaneamente ao `Plateau-Freeze` em `0x0C9:D4` / `0x354:D0`, testando diretamente a renormalização `softmax` de `L3_ATTN` vs. imputação fixa de `L3_LINEAR`.

### 5.3 Controles Obrigatórios de Não-Regressão

* **`OpelAstra`:** `testing` (benigno puro + `MultiECU8`), `replay`, `dosattack`, `Step 1B`, `Ramp 1B`, `Stale Replay`, `suffix_rec75`, `suffix_live`.
* **`RenaultClio`:** `testing` (benigno puro + `MultiECU8`), `dosattack` (`0x000`, `DLC = 8`) e `fuzzing_payload` (`0x18A`, `DLC = 8`). *(Nota de protocolo: `RenaultClio/replay.log` injeta `2C6#FFFFFFFFFFF0` com `DLC = 6`, ficando fora do filtro estrito `dlc_only_8 = True` da `v2.0`.)*
* **`Speedometer` e `Car-Hacking Fuzzing`:** ambos devem resultar em `num_l3_calibrated == 0` (*fallback* limpo, zero regressão).

---

## 6. Matriz de Testes de Contrato (TDD Definida Antes do Código)

Implementados em **`v2/test_marco3_contracts.py`** (integrado ao `v2/run_all_tests.py`) e na extensão de **`v2/csrc/test_c11_tsan.c`** (sob `TSan` e `ASan/UBSan`):

| # | Teste de Contrato | Invariante Verificado |
| :---: | :--- | :--- |
| **T1** | `test_c11_kv_triple_buffer_tsan_asan` | 3 *threads* POSIX reais sob `TSan` + `ASan/UBSan`: `PerIdKvTripleBuf` + `suspect_masked` (escritor único Thread 2, leitor único Thread 1) sem *data races*, `torn_errors == 0` e `Thread 1` estritamente não bloqueante. |
| **T2** | `test_l3_causal_frame_seq_and_monotonic_commit` | Slot com `slot.frame_seq >= seq_t` é mascarado na Fase A; *commit* tardio com `seq <= last_committed_seq` é rejeitado (nunca regride `PerIdKVCache`). |
| **T3** | `test_l3_age_expiration_and_valid_count_zero_fallback` | Parceiro com `age > T_max(m)` recebe `e = -inf`; quando todos os parceiros expiram (`valid_count == 0`), `L3_available = 0`, sem `NaN`/`Inf` e sem `SOFT_SUSPECT` espúrio. |
| **T4** | `test_l3_c_vs_numpy_numerical_parity` | Paridade numérica exata (`max_abs_err < 1e-4`) entre kernel C11 (`level3_cross_id.c`) e referência NumPy para `L3_ATTN`, `L3_ATTN_FIFO16` e `L3_LINEAR`. |
| **T5** | `test_l3_never_populates_block_prefix_or_block_full` | `ips_c11_may_admit_block_prefix(IPS_SRC_R_L3) == 0` e a combinação `IPS_SRC_L0_STATIC` + `IPS_SRC_R_L3` também retorna `0` em `uint16_t` (C11 e Python); `S2_L3_CROSSID` **nunca** insere em `Cache2_BLOCK_PREFIX` ou `Cache2_BLOCK_FULL`. |
| **T6a** | `test_l3_blame_isolation_suspect_masked` | Quando ID `A` está sob suspeita ativa (`suspect_masked[A] == 1` ou `t1_local_suspect_until_ns[A] >= t_now`), `A` é mascarado na Fase A de seus parceiros saudáveis `B, C`, impedindo cascata de FPs. |
| **T6b** | `test_l3_partner_recovery_after_unconfirmed_suspect` | Após uma suspeita isolada em `A` que o Estágio 2 julga benigna (`is_anom == 0`), a Thread 2 limpa `suspect_masked[A] = 0` e `A` volta a participar normalmente da atenção de `B, C`. |
| **T7** | `test_l3_shadow_admit_deferred_kv_commit` | Quadro sob `SRC_SHADOW_ADMIT` **não** atualiza `PerIdKVCache` antes da confirmação `is_anom == 0` do Estágio 2. |
| **T8 *(Bloqueante)*** | `test_l3_stage2_uses_immutable_causal_snapshot` | **Requisito bloqueante de aprovação:** avançar `PerIdKVCache` com quadros futuros enquanto um job aguarda na fila `Q_max` **não** altera `pred_l3`, `r_l3_prefix` nem o veredito do Estágio 2 para aquele job (zero vazamento futuro). |
| **T9** | `test_sim_phase_a_budget_and_d4_spillover` | No `sim_can_v2.py`, `a_out.exec_ns > code_budget_phase_a_ns` incrementa `deadline_misses_phase_a` e soma o excedente a `b1_out.exec_ns`, podendo disparar `deadline_misses_d4` se exceder `66 µs`. |
| **T10** | `test_l3_cadence_adaptive_confirm_guard_and_zero_latchup` | Janela `confirm_window_l3` e guarda `TTL_L3_guard` atingem `k_confirm = 2` e bloqueiam `Plateau-Freeze` tanto em IDs rápidos (`12,5 ms`) quanto lentos (`250 ms`), inclusive sob flag estático concorrente (`S2_DOMAIN_VIOL_PREFIX` não sombreia L3 nem popula `BLOCK_PREFIX`), com liberação imediata (`ALLOW`) no 1º quadro benigno coerente (`0` Bus-Off após fim do ataque). |
| **T11** | `test_t11_min_partner_support_and_t2_sole_writer_guard` | Sob empate `1-contra-1` (`valid_partners_count == 1`), L3 não arma `suspect_masked` nem `L3_CROSSID_GUARD_BLOCK` (`l3_low_support_suppressed >= 5`, `S2_L3_INSUFFICIENT_SUPPORT`); valida piso `TTL_L3_guard >= 100 ms` (≥ 2× `Bus-Off` `50 ms`) e a invariante de escritor único da Thread 2 sobre `_id_l3_guard_until_ns` (`on_phase_b1` nunca muta diretamente o mapa). |

---

## 7. Protocolo de Avaliação Pareada, Critérios do *Gate* e Fronteiras de Declaração

### 7.1 Protocolo de Avaliação Pareada (`Marco 3` vs. `Marco 2`)

Para eliminar qualquer artefato de amostragem ou seleção de episódios:
* Todas as variantes (`Marco2_AR4_i16_k2`, `L3_ATTN`, `L3_ATTN_FIFO16`, `L3_LINEAR`) executam sobre **exatamente os mesmos traços cronológicos, mesmos episódios injetados, mesma `SimConfig` e mesmas sementes**.
* Reportam-se separadamente por **veículo (`OpelAstra`, `RenaultClio`, `Speedometer`, `Car-Hacking`), alvo e injetor**:
  * Diferença pareada de prevenção integrada `ΔPrev` (em pontos percentuais, sobre os mesmos episódios) acompanhada de **intervalo de confiança bootstrap pareado de 95%** (`2.000` reamostragens sobre episódios);
  * Diferença pareada de disrupção benigna `ΔDisr1st` e `ΔPermLoss` calculadas **exatamente sobre os mesmos quadros benignos**;
  * Distribuições de latência medidas em C (`P50`, `P95`, `P99`, `P99.9`, `Max`) para `L3 Phase A` (por variante), `L3 Phase B1` e `L3 Phase C`, além do *breakdown* completo de memória C (`rt_path_c_bytes` + `stage2_async_c_bytes`, `python_runtime_excluded = true`).

### 7.2 Critérios Objetivos de Aprovação (*Gate* do Marco 3)

O Marco 3 é tratado estritamente como **hipótese experimental independente**:
1. **Critérios para integração na arquitetura recomendada (`v2.0` final):**
   * **Tempo real C:** `PhaseAMiss = 0`, `D4Miss = 0` e `D7Miss = 0` em todas as execuções; `L3 Phase A P99` abaixo de `60 µs`; RAM RT C adicional `< 250 KiB`.
   * **Ganho pareado comprovado sobre o piso do Passo 3a:** ganho líquido expressivo (`ΔPrev ≥ +50 p.p.` nos ataques validados como cegos ao Marco 2 no Passo 3a) em **ambos os veículos independentes** (`OpelAstra` e `RenaultClio`).
   * **Disponibilidade e não-regressão:** `ΔDisr1st ≤ +0,15 p.p.` em `OpelAstra_benign` e `RenaultClio_benign`, `0` regressão em `Speedometer`/`Car-Hacking` (`num_l3_calibrated == 0`), e preservação da eficácia dos Marcos 1 e 2.
   * **Seleção honesta da arquitetura vencedora:** se **`L3_LINEAR`** empatar ou superar **`L3_ATTN`** (inclusive em `Partner-Silence`) com menor custo em C, **`L3_LINEAR`** será declarado vencedor e `L3_ATTN`/`L3_ATTN_FIFO16` serão documentados como ablação; se nenhum modelo cumprir os requisitos, o Marco 3 será registrado como estudo negativo rigoroso.
2. **Fronteiras explícitas de escopo (honestidade científica):**
   * Em Modo B, ataques *Cross-ID* *in-cadence/in-range* preservam **`FFE >= 1` por burst** (por projeto anti-*latch-up*).
   * Ataques coordenados simultâneos em **todos** os IDs de um cluster físico permanecem fora do escopo de verificação passiva inter-ID.
   * Medições em Linux não-RT validam custo médio/cauda em C; garantias formais de WCET e o daemon C integral pertencem à trilha `v1.1`.
