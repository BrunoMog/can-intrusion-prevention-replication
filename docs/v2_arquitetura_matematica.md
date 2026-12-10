# Especificação Matemática e Arquitetural — CAN-IPS `v2.0`

**Branch:** `v2-research`  
**Documentos relacionados:**
* Roadmap geral e histórico de decisões: `docs/v2_roadmap.md`
* Revisão bibliográfica formal pós-2021: `docs/revisao_bibliografica_can_ips.md`

Este documento consolida o desenho arquitetural, as equações exatas, as estruturas de dados em C, o protocolo de sincronização *lock-free* e o protocolo experimental sem vazamento para a implementação modular da extensão `v2.0` do IPS automotivo em barramento CAN 2.0A (`500 kbps`).

---

## 1. Linha do Tempo Física Unificada (`500 kbps`, $T_{\text{bit}} = 2\,\mu\text{s}$)

Um quadro CAN 2.0A padrão com $\text{DLC}=8$ possui 108 bits nominais ($216\,\mu\text{s}$, sem *bit stuffing*):
* **SOF + ID (11 bits) + RTR + IDE + r0 + DLC (4 bits):** `19 bits` ($38\,\mu\text{s}$).
* **Primeiros 5 bytes de dados ($D_0 \dots D_4$):** `40 bits` ($80\,\mu\text{s}$).
* **Restante do quadro ($D_5 \dots D_7$ + CRC + ACK + EOF):** `49 bits` ($98\,\mu\text{s}$); descontando os `6 bits` necessários para injetar o *Active Error Flag* antes do EOF, restam `43 bits` = **$86\,\mu\text{s}$** após o 5º byte (ou apenas `19 bits` = **$38\,\mu\text{s}$** após o 8º byte).

A arquitetura `v2.0` explora **três fases causais** ao longo da recepção do quadro:

```
SOF ──[19b: 38us]──▶ FIM DO CAN ID + DLC ──[40b: 80us]──▶ FIM DO 5º BYTE ──[43b: 86us até bloqueio]──▶ EOF ──▶ PÓS-EOF
                         │                                      │                                              │
                   FASE A (Pré-Byte 0)                   FASE B (Caminho Crítico)                       FASE C (Assíncrono)
                   • Whitelist Bitmap (256 B)            • Cache 2 Particionada (5B + Δt)               • Worker_Stage2 (ID+8B)
                   • Guarda de Cadência Δt_i             • S_static (iForest uint8)                     • Atualiza Cache2_ALLOW/BLOCK
                   • Prefetch L1 de State[slot]          • S_temp (Nível 1 / 2 / 3)                     • Atualiza h_{i,t} / KV-Cache
                   • Nível 3: Query q_t no KV-Cache      • Fusão Conformal (3 Zonas)                      SOMENTE pós-ALLOW!
```

### 1.1 Fase A — Chegada do `CAN ID` (`~80 µs` antes do 5º byte)
1. **Whitelist de `CAN IDs` em Bitmap (`256 bytes` na cache L1, $\mathcal{O}(1)$):**
   $$\text{valid}(c_t) = (\texttt{id\_whitelist}[c_t \gg 3] \gg (c_t \,\&\, 7)) \,\&\, 1$$
   Para `CAN ID` padrão de 11 bits ($0 \dots 2047$), se $\text{valid}(c_t) = 0$ (ex.: IDs inexistentes em *Fuzzing* ou injeções diagnósticas `7xx` não autorizadas), dispara **`HARD_BLOCK` imediato** sem aguardar o payload.
2. **Guarda Temporal de Cadência $\Delta t_i$ ($\mathcal{O}(1)$ em inteiros):**
   Usando carimbo monotônico inteiro `uint64_t` em microssegundos:
   $$\Delta t_i = t_{\text{atual}} - t_{\text{último válido}}(i), \qquad R_{\Delta t}(i, t) = \max\!\left(0,\; \frac{\mu_{\Delta t, i} - \Delta t_i}{\sigma_{\Delta t, i} + \epsilon_{\Delta t}}\right)$$
   Barra ataques *DoS* (ex.: `000` a 4 pacotes/ms) e *Replay* acelerado (ex.: `10×` mais rápido em `OpelAstra`/`RenaultClio`) antes mesmo do 1º byte de dados.
3. **Pré-busca L1 e Pré-computação por Ramo (*Branch-wise Precomputation*):**
   Mapeia $c_t \to \text{slot} = \texttt{id\_to\_slot}[c_t] \in [0, M_{\text{ids}}-1]$, carrega `State[slot]` na cache L1 e, quando o **Nível 3** está ativo, dispara o cálculo de $\hat{x}_t^{(5)}$ a partir do `KV-Cache` **em paralelo com a chegada dos bytes $D_0 \dots D_4$**.

### 1.2 Fase B — Caminho Crítico no 5º Byte (`<= 86 µs`)

#### Causalidade Física da Cache 2 Particionada
Na `v1.0` (simulador de traços completos), a Cache 2 era indexada por `(CAN_ID, D0..D7)`. Em um barramento físico real, porém, no instante do 5º byte os bytes $D_5 \dots D_7$ ainda não trafegaram — e se o Estágio 1 injetar um *Active Error Flag* no 5º byte, $D_5 \dots D_7$ nem chegam a existir no fio.

Na `v2.0`, essa causalidade fecha diretamente com a **Política de 3 Zonas**:
* **`HARD_BLOCK`:** aborta imediatamente no 5º byte (*Active Error Flag*), sem depender dos 3 bytes finais.
* **`SOFT_SUSPECT` (Zona Cinzenta):** no modo *Shadow-Verify* (ou política consciente de `TEC`), permite que o 1º quadro suspeito brando complete os 8 bytes $\to$ `Worker_Stage2` avalia os **8 bytes completos** pós-EOF $\to$ grava o veredito em **`Cache2_ALLOW`** ou **`Cache2_BLOCK`** (tabelas associativas estáticas limitadas de capacidade fixa, indexadas por `(CAN_ID, D0..D4)` com TTL *lazy* em `uint64_t` microssegundos + guarda de cadência $\Delta t_i$) para resposta $\mathcal{O}(1)$ no 5º byte nos quadros seguintes.
* *(Nota de transparência:* alterações maliciosas que copiem exatamente `(CAN_ID, D0..D4)` e modifiquem apenas `D5..D7` permanecem informacionalmente indistinguíveis no 5º byte e só podem ser auditadas pós-EOF pelo Estágio 2.)*

#### Fusão Desacoplada + Calibração Conformal em 3 Zonas
Para evitar o **efeito de diluição de atributos** do `IsolationForest` (comprovado no *Speedometer* da `v1.0`: `99,12%` em `3F` $\to$ `90,88%` em `8F`), os sinais estático e temporal **não** são concatenados em um vetor gigante no `iForest_5F`. Em vez disso, cada detector produz um escore de não-conformidade $R_k(x)$ (maior = mais anômalo), convertido em **p-valor conformal** usando um bloco de calibração normal *held-out* $\mathcal{D}_{\text{cal}}$:

$$p_k(x) = \frac{1 + \left|\left\{j \in \mathcal{D}_{\text{cal}} : R_k(x_j) \ge R_k(x)\right\}\right|}{|\mathcal{D}_{\text{cal}}| + 1}, \qquad p_{\min}(x) = \min\!\big(p_{\text{static}}(x),\; p_{\text{temp}}(x),\; p_{\Delta t}(x)\big)$$

Na implementação em C em tempo real, não é necessário varrer $\mathcal{D}_{\text{cal}}$ por quadro: basta pré-computar offline os quantis exatos $\tau_{k,\text{soft}}$ e $\tau_{k,\text{hard}}$ correspondentes aos orçamentos de disrupção benigna $\alpha_{\text{hard}} < \alpha_{\text{soft}}$ (com correção de Bonferroni $\alpha / m$ se combinando $m$ testes), reduzindo a fusão a comparações $\mathcal{O}(1)$:

| Condição de Decisão | Zona | Ação no 5º Byte | Efeito em Cache / Estado Temporal |
| :--- | :--- | :--- | :--- |
| $p_{\min}(x) > \alpha_{\text{soft}}$ | **`ALLOW`** | Passa sem interferência | Libera atualização pós-EOF de $h_{i,t}$ e `KV-Cache` |
| $\alpha_{\text{hard}} < p_{\min}(x) \le \alpha_{\text{soft}}$ | **`SOFT_SUSPECT`** *(Zona Cinzenta)* | **Modo A:** `BLOCK` (`Error Flag`)<br>**Modo B (*Shadow-Verify* / *TEC-Aware*):** `ALLOW` no 1º alerta isolado | Registra em `Cache1`, despacha `Worker_Stage2`, **congela** atualização de $h_{i,t}$ até validação `ALLOW` |
| $p_{\min}(x) \le \alpha_{\text{hard}}$ | **`HARD_BLOCK`** *(Anomalia Severa)* | **`BLOCK` síncrono imediato** (`Active Error Flag`) | Registra em `Cache1`/`Cache2_BLOCK`, **nunca** atualiza $h_{i,t}$ nem `KV-Cache` |

### 1.3 Fase C — Pós-EOF Assíncrono e Blindagem Anti-Poisoning
* **Regra de Ouro:** apenas quadros que receberam **`ALLOW` direto** ($p_{\min} > \alpha_{\text{soft}}$) ou **`ALLOW` validado pelo Estágio 2** atualizam `last_valid_ts`, estatísticas incrementais (Nível 1), previsão $\hat{x}_{i,t+1}^{(5)}$ (Nível 2) e o `KV-Cache` global (Nível 3).
* Isso impede ataques lentos de **envenenamento do histórico (*History Poisoning*)** onde quadros anômalos aceitos empurrariam gradualmente a média móvel ou o contexto da atenção.

---

## 2. Especificação Matemática da Escada de Ablação (Níveis 0 $\to$ 3)

### Nível 0 — `iForest_5F` Quantizado em Inteiros (*Baseline* Otimizado)
No motor atual (`poc_ips/fast_iforest.c`), cada nó compara `(double)x[feat] <= thresh` e o final avalia `exp2(-depth_sum / (T * c_max)) - offset`. Como cada byte de payload é um inteiro $x_b \in \{0, \dots, 255\}$ (`uint8_t`) normalizado por $x_b / 255$:
$$x_b / 255 \le p \iff x_b \le \lfloor 255 \cdot p \rfloor \quad (\text{comparação pura de }\texttt{uint8\_t})$$
* Profundidades de folha $d_\ell \in [0, 30]$ são quantizadas em *fixed-point* `uint16_t`: $d_\ell^{\text{q}} = \text{round}(256 \cdot d_\ell)$.
* Como $s(x) = -2^{-\text{depth\_sum}/(T \cdot c_{\max})}$ é estritamente crescente em `depth_sum`, **elimina-se `double` e `exp2()` do caminho crítico**: o escore de não-conformidade é $R_{\text{static}}(x) = -\sum_{t=1}^{T} d_{\ell(t)}^{\text{q}}$ em `int32_t`.

### Nível 1 — Estatísticas Incrementais Multi-Escala por `CAN ID` ($\mathcal{O}(1)$)
Para cada `CAN ID` conhecido (`slot` $\in [0, M_{\text{ids}}-1]$) e cada byte $b \in \{0..4\}$:
* **Derivada rápida (1 passo):** $|x_{t,b} - x_{i,t-1}^{(b)}|$ (detecta saltos abruptos *in-range*, ex.: RPM `2100 -> 5500`);
* **EMA lenta (deriva sustentada):**
  $$\mu_{i,t}^{(b)} = (1 - \lambda)\,\mu_{i,t-1}^{(b)} + \lambda\,x_{i,t}^{(b)}, \qquad \lambda \in \left\{\frac{1}{16}, \frac{1}{32}\right\}$$
  *(Implementável em C com puro bit-shift `>> 4` ou `>> 5` em representação fixed-point `uint16_t`.)*
* **Escalas calibradas offline (sobre Bloco 2 normal, usando MAD/desvio robusto):** $\sigma_{\Delta, i, b}$ e $\sigma_{\text{ema}, i, b}$, com piso de estabilidade $\epsilon = 0{,}5$ (prevenindo divisão por zero em bytes constantes, ao contrário de Liu *et al.*, 2025, e amortecendo automaticamente bytes de contador/CRC cujo $\sigma$ é alto).
* **Escore de não-conformidade Nível 1 (`< 0,2 µs` no 5º byte):**
  $$R_{\text{L1}}(i, t) = \max_{b \in \{0..4\}} \left(\frac{|x_{t,b} - x_{i,t-1}^{(b)}|}{\sigma_{\Delta, i, b} + \epsilon}\right) + \beta \cdot \frac{1}{5}\sum_{b=0}^{4} \frac{|x_{t,b} - \mu_{i,t-1}^{(b)}|}{\sigma_{\text{ema}, i, b} + \epsilon}$$
  *(O operador $\max$ na derivada impede que a anomalia em um único byte seja diluída pelos outros 4 bytes estáticos.)*
* **Pegada de memória:** ~`56 bytes` por `CAN ID` ($\times 85 \text{ IDs} \approx \mathbf{4{,}7\text{ KB}}$, 100% residente em L1).

### Nível 2 — Preditor Causal Pré-Computado entre Frames (AR / MLP por ID)
Avalia se um preditor paramétrico treinado sobre o histórico completo de 8 bytes traz ganho mensurável sobre o Nível 1:
* **Variante 2a — Regressão Linear Autorregressiva AR($k$) por `CAN ID` ($k = 4$):**
  $$\hat{x}_{i,t}^{(5)} = \mathbf{b}_i + \sum_{m=1}^{4} \mathbf{W}_{i,m}\,x_{i,t-m}^{(8)} + \mathbf{w}_{\Delta t, i}\,\log(1 + \Delta t_{i,t-1})$$
  * Entrada: `33` escalares (`4 × 8` bytes + $\log(1+\Delta t)$) $\to$ `5` saídas (`165` pesos + `5` vieses por ID).
  * Treinamento convexo em solução fechada (*Ridge Regression*): $\Theta_i = (X_i^\top X_i + \gamma I)^{-1} X_i^\top Y_i$, usando apenas tráfego normal.
* **Variante 2b — MLP Causal Compacta (`33 -> 16 (ReLU) -> 5`):** ~`629` parâmetros, treinada via *Huber Loss* apenas em tráfego normal para capturar dinâmicas não lineares.
* **Execução desacoplada:**
  * *Entre frames (pós-`ALLOW`):* a *thread* temporal pré-computa e grava $\hat{x}_{i,t}^{(5)}$ em `pred_next[slot]`.
  * *No 5º byte (`< 0,2 µs`):* calcula apenas o resíduo normalizado:
    $$R_{\text{L2}}(i, t) = \max_{b \in \{0..4\}} \frac{|x_{t,b} - \hat{x}_{i,t,b}|}{\sigma_{\text{res}, i, b} + \epsilon}$$

### Nível 3 — *ID-Triggered KV-Cached Cross-ID Micro-Attention*
Projetado especificamente para capturar **correlações físicas entre múltiplos `CAN IDs` sem arquivo DBC** (ex.: consistência conjunta entre RPM, velocidade, marcha e acelerador) respeitando `< 86 µs` em C puro.

#### A. Atualização Assíncrona do `KV-Cache` Global (Fase C, pós-`ALLOW`)
Mantemos um *ring buffer* global estático dos últimos quadros aprovados de **quaisquer** `CAN IDs` no barramento (janela efetiva $L = 16$, capacidade física do buffer $2L = 32$ para leitura *lock-free* sem sobreposição).

Para cada quadro completo aprovado $u = (c_u, x_u^{(8)}, \Delta t_u)$, a *thread* assíncrona monta o token $h_u \in \mathbb{R}^{18}$:
$$h_u = \left[\text{Emb}_{\text{ID}}(c_u) \in \mathbb{R}^{8},\;\; \frac{x_u^{(8)}}{255} \in \mathbb{R}^{8},\;\; \log(1+\Delta t_{\text{global}, u}),\;\; \log(1+\Delta t_{\text{id}, u})\right]$$
e projeta Key e Value ($d = 16$, $H = 2$ cabeças de dimensão $d_h = 8$):
$$k_u = W_K h_u \in \mathbb{R}^{16}, \qquad v_u = W_V h_u \in \mathbb{R}^{16}$$
gravando `(k_u, v_u)` no próximo slot do *ring buffer* e atualizando atomicamente `head_idx` (`__atomic_store_n(&kv.head, next, __ATOMIC_RELEASE)`).

#### B. Inferência Antecipada na Chegada do `CAN ID` (Fase A, em paralelo com `D0..D4`)
Assim que os 11 bits do `CAN ID` ($c_t$) chegam (~`80 µs` antes do 5º byte), a Query é computada **sem depender do payload atual** (evitando vazamento de identidade e permitindo rodar durante a recepção dos 5 bytes!):
$$q_t = W_Q \left[\text{Emb}_{\text{ID}}(c_t),\;\; \log(1+\Delta t_{\text{global}, t}),\;\; \log(1+\Delta t_{\text{id}, t})\right] \in \mathbb{R}^{16}$$
O leitor lê `head_idx` (`__ATOMIC_ACQUIRE`) e aplica *Cross-Attention* sobre os $L = 16$ pares `(k_u, v_u)` mais recentes do *ring buffer*:
$$\alpha_{t,u}^{(h)} = \text{softmax}_u\!\left(\frac{\langle q_t^{(h)}, k_u^{(h)} \rangle}{\sqrt{8}}\right), \qquad o_t^{(h)} = \sum_{u=1}^{16} \alpha_{t,u}^{(h)}\,v_u^{(h)}, \qquad h \in \{1, 2\}$$
$$\hat{x}_t^{(5)} = W_{\text{out}}\cdot \text{ReLU}\!\left(W_1 \big[o_t^{(1)} \,\|\, o_t^{(2)} \,\|\, q_t\big] + b_1\right) + b_{\text{out}} \in \mathbb{R}^{5}$$

* **Variante Heteroscedástica (opcional recomendada para *Rolling Counters* / CRC):** a cabeça final prevê tanto a média $\hat{x}_t^{(5)}$ quanto a log-variância $\log \hat{\sigma}_t^2 \in \mathbb{R}^5$, treinada com *Gaussian Negative Log-Likelihood*:
  $$\mathcal{L}_{\text{NLL}} = \frac{1}{5}\sum_{b=0}^{4}\left(\frac{(x_{t,b} - \hat{x}_{t,b})^2}{2\hat{\sigma}_{t,b}^2} + \frac{1}{2}\log \hat{\sigma}_{t,b}^2\right)$$
  Assim, a rede aprende automaticamente a atribuir $\hat{\sigma}_{t,b}$ alto a bytes de contador/CRC imprevisíveis e $\hat{\sigma}_{t,b}$ baixo a bytes físicos correlacionados!
* **No 5º byte (`< 0,2 µs`):** $\hat{x}_t^{(5)}$ já está pronto na cache L1; calcula-se apenas o resíduo $R_{\text{L3}}(c_t, t) = \max_{b\in\{0..4\}} |x_{t,b} - \hat{x}_{t,b}| / (\hat{\sigma}_{t,b} + \epsilon)$.

#### C. Orçamento Exato de Computação e Memória do Nível 3

| Componente (com $L=16, d=16, H=2, d_h=8$) | Operações (MACs) | Memória (`float32` / `int16`) |
| :--- | :---: | :---: |
| Projeção Query $q_t$ ($10 \to 16$) | `160` | `0,6 KB` / `0,3 KB` |
| Produto $q_t K^\top$ ($2 \times 16 \times 8$) | `256` | *(usa KV-Cache)* |
| `softmax` ($2 \times 16$) | `32 exp` | — |
| Combinação $\alpha V$ ($2 \times 16 \times 8$) | `256` | *(usa KV-Cache)* |
| Cabeça MLP ($32 \to 16 \to 5$ ou $10$) | `592`–`672` | `2,4 KB` / `1,2 KB` |
| Embeddings `Emb_ID` ($128 \times 8$) + $W_K, W_V$ ($18 \times 16 \times 2$) | *(assíncrono)* | `6,4 KB` / `3,2 KB` |
| **`KV-Cache` estático ($32 \times 16 \times 2$)** | *(assíncrono)* | **`4,0 KB` / `2,0 KB`** |
| **Total no caminho crítico (Fase A)** | **~`1.264`–`1.344` MACs** | **~`13,4 KB` / `6,7 KB` totais (100% em L1)** |

Em C compilado (`-O3`), ~1.300 MACs levam **`~1–4 µs`** em uma Raspberry Pi 4 (e ainda executam durante os `80 µs` de recepção dos 5 primeiros bytes, com **custo líquido ~0 µs** após o 5º byte!).

---

## 3. Estruturas de Dados C Propostas (Sem Alocação Dinâmica no *Hot Path*)

```c
// Cache 2 particionada 4-Way Set-Associative com expiração lazy por inteiro (uint64_t us)
typedef struct {
    uint64_t key_prefix;   // (can_id << 40) | (D0..D4 packed)
    uint64_t expires_us;   // tick monotônico inteiro (zero float, zero sweep linear)
    uint16_t uses_left;    // cota opcional de revalidação periódica
    uint8_t  ref_bit;      // bit Clock / Second-Chance ou contador LFU
    uint8_t  valid;        // 0 = vazio, 1 = ocupado
} Cache2Slot;

// Estado temporal por CAN ID (Nível 1 + Nível 2)
typedef struct {
    uint64_t last_valid_us;
    uint32_t dt_mean_us;
    uint32_t dt_std_us;
    uint8_t  last_payload[8];
    uint16_t ema_q8[5];       // EMA em fixed-point Q8.8 (bit-shift)
    float    pred_next[5];    // pré-computado entre frames (Nível 2)
    uint16_t warmup_count;    // evita falsos alarmes no cold-start / pós-Bus-Off
} CanIdTemporalState;

// KV-Cache global lock-free (Nível 3)
typedef struct {
    float K[32][16];          // 2*L = 32 slots em ring buffer estático
    float V[32][16];
    uint32_t head;            // atualizado via __atomic_store_n (RELEASE)
    uint32_t count;           // número de frames válidos inseridos (warm-up até L=16)
} GlobalKVCache;
```

---

## 4. Protocolo Experimental e Proteções Metodológicas (`Eixo 3`)

1. **Particionamento estritamente cronológico em 3 blocos (sem `rng.shuffle`):**
   * **Bloco 1 (75% iniciais do tráfego normal de treino):** ajusta `iForest` inteiro, parâmetros Nível 1, pesos AR/MLP Nível 2 e Micro-Atenção Nível 3;
   * **Bloco 2 (25% finais do tráfego normal de treino — *held-out*):** calibra $\sigma_{\text{res}}$ e os quantis conformais ($\alpha_{\text{soft}}, \alpha_{\text{hard}}$) sem viés de *overfitting*;
   * **Bloco 3 (teste cronológico cego):** executa os cenários de ataque no simulador CAN 2.0A com `Dual-Cache` particionada e `TEC`/`Bus-Off`.
2. **Proteção de *Cold-Start* e pós-*Bus-Off* / *Suspension*:**
   * Enquanto `kv.count < 16` ou `state.warmup_count < k_warm` (ex.: `4`), o módulo temporal fica inibido (não bloqueia por resíduo), mantendo Whitelist + `iForest_5F` cobrindo o barramento até a janela normal recompor.
3. **Bateria de Cenários de Avaliação:**
   * **Regressão nos ataques clássicos:** `Car-Hacking` (`Fuzzing`, `Drive Gear`, `RPM Gauge`) + `Prototype Speedometer` (garantindo que os Níveis 1–3 não degradam a `v1.0`);
   * **Ataques temporais reais (já no disco):** `datasets/DoS_dataset.csv`, `datasets/data/OpelAstra/` (`replay.log`, `dosattack.log`) e `datasets/data/RenaultClio/` (`replay.log`, `dosattack.log`);
   * **Ataques furtivos sintéticos controlados:** (i) salto abrupto *in-range* (ex.: $D_2 \in [0, 28]$ em `0x05A0` ou RPM válido incompatível com $t-1$); (ii) deriva gradual (*ramp*); (iii) **quebra de correlação *Cross-ID*** (forjar RPM alto enquanto velocidade/marcha indicam veículo parado — teste decisivo entre Nível 1/2 e Nível 3!);
   * **Métricas obrigatórias:** Recall por tipo de ataque, Precisão/F1 sob proporção real, taxa de disrupção benigna vs. orçamento $\alpha$, eventos de `Bus-Off`, quadros legítimos perdidos, pegada de memória (KB) e latência em C (`P50`/`P95`/`P99`/`Max`).
