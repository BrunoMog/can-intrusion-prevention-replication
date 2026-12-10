# Especificação Matemática e Arquitetural — CAN-IPS `v2.0` (Revisada)

**Branch:** `v2-research`  
**Documentos relacionados:**
* Roadmap faseado e questão de pesquisa: `docs/v2_roadmap.md`
* Revisão bibliográfica estruturada pós-2021: `docs/revisao_bibliografica_can_ips.md`

Este documento consolida o desenho arquitetural, o modelo de ameaça, as equações exatas, as estruturas em C com sincronização consistente (*Seqlock*), as restrições físicas de interface de hardware e o protocolo experimental cronológico para a evolução faseada `v2.0` do IPS automotivo em barramento CAN 2.0A (`500 kbps`).

> **Nota Metodológica sobre Estimativas de Desempenho:** Todos os valores sub-microssegundo/microssegundo e de residência em cache L1/L2 indicados abaixo constituem **hipóteses de projeto baseadas em contagem de operações e bytes**, devendo ser empiricamente aferidos na plataforma-alvo com temporizadores de resolução em nanossegundos (`CLOCK_MONOTONIC_RAW` / contadores de ciclos de hardware PMU), nunca presumidos a priori.

---

## 1. Modelo de Ameaça, Viabilidade Física e Linha do Tempo (`500 kbps`)

### 1.1 Modelo de Ameaça e Escopo de Cada Camada
Considera-se um adversário conectado ao barramento CAN (via OBD-II, telemática ou ECU comprometida) capaz de injetar quadros forjados:
1. **Injeção com ID inédito ou payload fora de distribuição (*Fuzzing*, *Spoofing* bruto):** Alvo do filtro de ID e do detector estático `iForest_5F` (Nível 0).
2. **Inundação e *Replay* acelerado (*DoS*, *Replay* com $\Delta t \ll \mu_{\Delta t}$):** Alvo da guarda de cadência $\Delta t_i$ na chegada do `CAN ID`.
3. ***Replay* em cadência nominal ou desacelerada e *Masquerade*:** Um quadro legítimo antigo reproduzido exatamente no período esperado ($\Delta t \approx \mu_{\Delta t}$) **não** é detectável apenas pela guarda de cadência $\Delta t_i$. Sua detecção depende de inconsistência na evolução do payload (Níveis 1–2) ou de inconsistência *Cross-ID* com o estado atual dos demais subsistemas do veículo (Nível 3); caso o veículo esteja exatamente no mesmo regime estacionário do quadro regravado, o ataque pode permanecer indistinguível sem autenticação criptográfica.
4. **Adulteração exclusiva do sufixo ($D_5, D_6, D_7$) preservando prefixo válido $(c_t, D_0 \dots D_4)$:** Informacionalmente indistinguível no instante do 5º byte; não pode ser prevenida no quadro atual com decisão em $N=5$, mas **deve** ser auditada pós-EOF para impedir evasão persistente via cache.

### 1.2 Restrição Crítica da Interface Física de Hardware (Limitação do `MCP2515`)
Um quadro CAN 2.0A padrão ($\text{DLC}=8$) possui 108 bits nominais ($216\,\mu\text{s}$ a `500 kbps`, $T_{\text{bit}} = 2\,\mu\text{s}$, sem *bit stuffing*):
* **SOF + ID (11b) + Controle/DLC:** `19 bits` ($38\,\mu\text{s}$).
* **Primeiros 5 bytes ($D_0 \dots D_4$):** `40 bits` ($80\,\mu\text{s}$).
* **Sufixo ($D_5 \dots D_7$ + CRC + ACK + EOF):** `49 bits` ($98\,\mu\text{s}$); descontando os `6 bits` ($12\,\mu\text{s}$) do *Active Error Flag*, o teto teórico no fio após o 5º byte é `43 bits` = **$86\,\mu\text{s}$**, mas o **orçamento real disponível para software** é estritamente menor:
  $$T_{\text{code\_budget}}(N=5) = 86\,\mu\text{s} - \big(T_{\text{rx\_decode}} + T_{\text{io/ipc}} + T_{\text{tx\_prop}} + T_{\text{os\_jitter}}\big)$$

> **Bloqueador de Hardware Identificado (`MCP2515` SPI convencional):** Conforme especifica o *datasheet* do controlador Microchip `MCP2515` (citado no setup do artigo-base de 2021), o quadro recebido no *Message Assembly Buffer (MAB)* só é transferido para `RXB0`/`RXB1` e só gera interrupção SPI **após a validação completa do quadro (pós-EOF)** — além de não oferecer comando SPI nativo para injetar 6 bits dominantes arbitrários no meio de um quadro alheio.  
> Portanto, uma realização física real (`v1.1`/`v2.0` em bancada) **não pode depender do fluxo SPI padrão do `MCP2515`**: exige **desserialização bit a bit direta do pino `CAN_RX` do transceptor (`MCP2551`/`TJA1050`)** (incluindo *bit unstuffing* em tempo real para entregar `CAN_ID` no bit 19 e `D0..D4` no byte 5) e **acionamento direto de `CAN_TX` por 6 tempos de bit ($12\,\mu\text{s}$)**, viável a baixo custo via: (i) máquina de estados PIO em `RP2040`/`RP2350`; (ii) timer/GPIO em MCU dedicado acoplado ao transceptor; ou (iii) pequena lógica programável (CPLD/FPGA). Enquanto avaliada em software, a `v2.0` modela explicitamente esse canal idealizado de *streaming* de bytes parciais.

### 1.3 Linha do Tempo em Três Fases Causais

```
SOF ──[19b: 38us]──▶ FIM DO CAN ID + DLC ──[40b: 80us]──▶ FIM DO 5º BYTE ──[<= T_code_budget]──▶ EOF ──▶ PÓS-EOF (Assíncrono)
                         │                                      │                                            │
                   FASE A (Pré-Byte 0)                   FASE B (Caminho Crítico)                     FASE C (Pós-Quadro Completo)
                   • Filtro ID (Provisionado/Aberto)     • Cache2 (Prefixo 5B + Δt)                   • Auditoria O(1) do Sufixo D5..D7!
                   • Guarda de Cadência Δt_i             • S_static (iForest uint8)                   • Worker_Stage2 (Fila Limitada)
                   • Prefetch State[slot] (Seqlock)      • S_temp (Nível 1 / 2 / 3)                   • Commit Monotônico por seq_id
                   • Nível 3: Query q_t com idade τ      • Política de 3 Zonas Calibrada                (Anti-Poisoning + In-Order)
```

#### Fase A — Chegada do `CAN ID` (`~80 µs` antes do 5º byte)
1. **Política de Identificadores em Dois Modos (Configurável vs. *Plug-and-Play*):**
   Uma *whitelist* estrita viola a premissa *plug-and-play* caso o veículo ative em campo IDs legítimos raros (diagnóstico, opcionais, modos de falha) ausentes no treino. Por isso, definem-se dois modos explícitos usando o bitmap `id_seen[256]` (`256 bytes`):
   * **Modo Provisionado (Rede Conhecida):** $\text{seen}(c_t) = 0 \implies$ `HARD_BLOCK` imediato.
   * **Modo Aberto (*Plug-and-Play* sem DBC — padrão):** $\text{seen}(c_t) = 0 \implies$ **não** bloqueia cegamente na Fase A; marca o quadro como `SOFT_SUSPECT` e delega ao detector global (`iForest_5F` / `9F_Global`), evitando derrubar funções legítimas raras.
2. **Guarda Temporal de Cadência $\Delta t_i$ ($\mathcal{O}(1)$):**
   Com relógio monotônico inteiro (`ts_ns`), para `CAN ID` conhecido com último carimbo aprovado `last_valid_ns`:
   $$\Delta t_i = t_{\text{atual}} - t_{\text{último válido}}(i), \qquad R_{\Delta t}(i, t) = \max\!\left(0,\; \frac{\mu_{\Delta t, i} - \Delta t_i}{\sigma_{\Delta t, i} + \epsilon_{\Delta t}}\right)$$
   *(Nota: se houver quadro anterior do mesmo ID pendente no Estágio 2, `dt_pending_gap` sinaliza que $\Delta t_i$ refere-se a $\ge 2$ períodos, evitando penalização espúria).*

---

## 2. Correção de Segurança da `Cache 2`, Exposição em *Shadow-Verify* e Ordenação Assíncrona

### 2.1 Semântica Corrigida de `Cache2_ALLOW` e `Cache2_BLOCK` (Prevenção de *Suffix Bypass*)
Indexar `Cache2_ALLOW` apenas pelo prefixo $P = (c_t, D_0 \dots D_4)$ sem auditar o sufixo $S = (D_5, D_6, D_7)$ permitiria a um atacante reutilizar um prefixo recém-aprovado para injetar sufixos maliciosos sem passar pelo Estágio 2 — e indexar `Cache2_BLOCK` por prefixo diante de anomalia restrita ao sufixo bloquearia quadros legítimos com mesmo prefixo.

A `v2.0` impõe **duas invariantes de correção**:
1. **`Cache2_ALLOW` com Sufixo Vinculado e Auditoria Obrigatória Pós-EOF:**
   * Cada entrada `Cache2_ALLOW` armazena o prefixo $P = (c_t, D_0 \dots D_4)$ **e** o sufixo completo validado $S_{\text{aprov}} = (D_5, D_6, D_7)$ (além de `expires_ns` e `uses_left`).
   * **No 5º byte:** se $P$ acerta `Cache2_ALLOW` **e** a guarda $\Delta t_i$ é satisfeita, suprime-se o *Error Flag* do Estágio 1 (resgatando a ECU legítima de `TEC += 8`), marcando o quadro com a flag `VERIFY_SUFFIX_AT_EOF`.
   * **No fim do quadro (Fase C, $\mathcal{O}(1)$):** o Coordenador compara o sufixo efetivamente recebido $S_{\text{rx}}$ com $S_{\text{aprov}}$. Se $S_{\text{rx}} \ne S_{\text{aprov}}$, a entrada `Cache2_ALLOW` é **imediatamente revogada** e o quadro completo é despachado com prioridade ao `Worker_Stage2`. Assim, o atacante nunca obtém *bypass* livre para alterar $D_5 \dots D_7$.
2. **Escopo Estrito de `Cache2_BLOCK` (Proteção de Prefixos Legítimos):**
   * Uma entrada em `Cache2_BLOCK` indexada pelo prefixo $P = (c_t, D_0 \dots D_4)$ **só pode ser inserida se o próprio prefixo $P$ violou o Estágio 1 ($S_{\text{static}}$ ou $S_{\text{temp}}$) E foi confirmado como `BLOCK` pelo Estágio 2**.
   * Caso um quadro tenha prefixo $P$ normal e anomalia detectada exclusivamente no sufixo $S_{\text{rx}}$ durante auditoria pós-EOF, o sistema **não** insere $P$ em `Cache2_BLOCK` (evitando bloquear quadros legítimos que compartilham $P$), registrando alerta de adulteração de sufixo e revogando qualquer `Cache2_ALLOW` associada a $P$.

### 2.2 Política de Três Zonas e Distinção entre Prevenção Imediata vs. *First-Frame Exposure*
Na zona intermediária `SOFT_SUSPECT`, distinguem-se explicitamente dois modos operacionais:
* **Modo A (*Strict Pre-EOF Prevention* — Tolerância Zero):** Injeta *Active Error Flag* já no 1º quadro suspeito e despacha o Estágio 2 (nos cenários onde o quadro completo anterior ou retransmissão permite avaliação, ou para IDs críticos de comando/atuadores onde **nenhum** quadro suspeito pode alcançar as ECUs).
* **Modo B (*Shadow-Verify* / *TEC-Aware* — Orientado à Disponibilidade):** Permite que o **1º quadro isolado** em `SOFT_SUSPECT` conclua a transmissão sem `TEC += 8`, avaliando os 8 bytes completos no Estágio 2 para bloquear rajadas subsequentes caso malicioso.
  * **Transparência no Modelo de Segurança:** O Modo B **não previne o 1º quadro** de um ataque inédito situado na zona cinzenta (as demais ECUs o recebem antes do veredito assíncrono); ele atua como **detecção no 1º quadro + prevenção a partir do 2º quadro**. Por isso, a avaliação separa obrigatoriamente: (i) *Taxa de Prevenção Imediata Pré-EOF*, (ii) *Taxa de Prevenção de Rajada Subsequente* e (iii) *Contagem de Exposição de Primeiro Quadro (`First-Frame Exposure — FFE`)*.

### 2.3 Ordenação Monotônica das Atualizações Assíncronas e Fila Limitada (*Backpressure*)
Para impedir corrupção temporal quando o quadro $t+1$ chega antes de o Estágio 2 concluir a análise do quadro $t$:
1. **Número de Sequência Global Monotônico (`uint64_t frame_seq`):** Atribuído na chegada de cada quadro no barramento (`1, 2, 3, ...`).
2. **Regra de *Commit* Monotônico (`seq > last_committed_seq`):**
   * Tanto `CanIdTemporalState` (por ID) quanto `GlobalKVCache` (global) armazenam `last_committed_seq`.
   * Se o Estágio 2 aprovar tardiamente um quadro `seq_1` **após** um quadro mais recente `seq_2 > seq_1` já ter atualizado o estado, o veredito tardio de `seq_1` **atualiza apenas `Cache2_ALLOW`**, sendo **descartado para mutação de estado temporal** (nunca retrocedendo `last_valid_ns`, `last_payload`, `EMA`, janela `AR` ou ordem de *tokens*!).
3. **Fila Limitada do Estágio 2 com *Fail-Closed* sob Saturação:**
   * A fila de entrada do `Worker_Stage2` possui capacidade estática fixa $Q_{\max}$ (ex.: `64` ou `128` *slots*, já deduplicados por `Cache 1` em estado `PENDING`).
   * Se um atacante inundar a zona cinzenta para encher a fila (`queue_count == Q_{\max}`), o Coordenador **nunca bloqueia à espera de vaga nem degrada para `ALLOW`**: todo novo `SOFT_SUSPECT` sob fila cheia reverte deterministicamente para **`BLOCK` imediato (*Fail-Closed*)**, registrando `stage2_queue_drops`.

---

## 3. Calibração de Risco em Séries Temporais Não Permutáveis

Em séries temporais automotivas, as mensagens exibem forte autocorrelação e mudanças de regime operacional (marcha lenta, aceleração urbana, rodovia), **violando a hipótese de permutabilidade (*exchangeability*)** exigida pelas garantias teóricas *distribution-free* do *Split Conformal* clássico.

Portanto, a `v2.0` adota a seguinte formulação rigorosa:
1. **Definição Operacional Precisa de $\alpha$:** Define-se $\alpha$ como a **taxa-alvo de disrupção benigna por quadro legítimo** ($\mathbb{P}(\text{bloqueio} \mid \text{quadro normal})$), monitorada tanto **globalmente** quanto **estratificada por `CAN ID`** (evitando que uma taxa global baixa esconda bloqueio severo de um único ID crítico).
2. **Quantis Empíricos Cronológicos vs. *Adaptive Conformal Inference (ACI)*:**
   * *Calibração Estática:* No bloco cronológico reservado $\mathcal{D}_{\text{cal}}$, extraem-se os quantis empíricos de não-conformidade para $m$ escores ortogonais ($S_{\text{static}}, S_{\text{temp}}, R_{\Delta t}$) aplicando correção conservadora de Bonferroni ($\alpha_{\text{hard}} / m$ e $\alpha_{\text{soft}} / m$). Isso fornece um **ponto de operação calibrado empiricamente**, sem reivindicar garantia teórica livre de distribuição sob mudança de regime (*distribution shift*).
   * *Variante Adaptativa (ACI — Gibbs & Candès):* Avalia-se opcionalmente a atualização online da taxa efetiva $\alpha_{t+1} = \text{clamp}(\alpha_t + \gamma(\alpha_{\text{alvo}} - \mathbb{I}[\text{alerta\_benigno}_t]))$ (alimentada apenas por falsos positivos confirmados pelo Estágio 2) para medir se a adaptação restaura o orçamento $\alpha_{\text{alvo}}$ sob mudança de regime de condução.

---

## 4. Especificação Revisada da Escada de Ablação (Níveis 0 $\to$ 3)

### Nível 0 — `iForest_5F` Quantizado em Inteiros (*Aproximação Controlada*)
* **Comparações de atributo exatas em `uint8_t`:** Para bytes discretos $x_b \in \{0,\dots,255\}$, $x_b / 255 \le p \iff x_b \le \lfloor 255 \cdot p \rfloor$ preserva **exatamente** o caminho de decisão nas árvores.
* **Quantização de profundidade das folhas (aproximação):** Nas folhas do `IsolationForest`, a profundidade efetiva soma o nível da folha ao termo harmônico fracionário $c(n_{\text{leaf}})$ (`average_path_length`). Portanto, quantizar $d_\ell^{\text{q}} = \text{round}(256 \cdot d_\ell)$ em `uint16_t` (Q8.8) e eliminar `exp2()` por monotonicidade ($R_{\text{static}} = -\sum_t d_{\ell(t)}^{\text{q}}$) é uma **aproximação numérica controlada**, não uma identidade algébrica exata.
* **Requisito de Verificação em Duas Partes:** A suíte de testes da `v2.0` deve comprovar separadamente: (1) paridade exata de caminho de ramos nas comparações `uint8_t`; e (2) erro máximo de quantização e taxa de inversão decisória (*flip rate*) frente ao modelo `float64`, especialmente em amostras mineradas próximas à fronteira ($|\text{score} - \text{offset}| \to 0$).

### Nível 1 — Estatísticas Incrementais Multi-Escala por `CAN ID` ($\mathcal{O}(1)$)
Para cada `CAN ID` conhecido (`slot` $\in [0, M_{\text{ids}}-1]$) e byte $b \in \{0..4\}$:
$$\mu_{i,t}^{(b)} = (1 - \lambda)\,\mu_{i,t-1}^{(b)} + \lambda\,x_{i,t}^{(b)}, \qquad \lambda \in \left\{\frac{1}{16}, \frac{1}{32}\right\}$$
$$R_{\text{L1}}(i, t) = \max_{b \in \{0..4\}} \left(\frac{|x_{t,b} - x_{i,t-1}^{(b)}|}{\sigma_{\Delta, i, b} + \epsilon}\right) + \beta \cdot \frac{1}{5}\sum_{b=0}^{4} \frac{|x_{t,b} - \mu_{i,t-1}^{(b)}|}{\sigma_{\text{ema}, i, b} + \epsilon}, \qquad \epsilon = 0{,}5$$
* **Pegada de memória:** ~`64 bytes`/ID $\times 85 \approx 5{,}4\text{ KB}$.
* **Ressalva Científica (Multimodalidade):** Sinais CAN frequentemente exibem múltiplos modos normais de operação (repouso, aceleração forte, troca de marcha). Uma única EMA e escala $\sigma$ por ID podem sofrer picos em transições legítimas abruptas — motivando tanto a proteção da Política de 3 Zonas quanto a comparação experimental contra os Níveis 2 e 3.

### Nível 2 — Preditor Causal Pré-Computado entre Frames (AR / MLP)
* **Variante 2a — AR($k=4$) Linear por `CAN ID` (*Ridge Regression*):**
  $$\hat{x}_{i,t}^{(5)} = \mathbf{b}_i + \sum_{m=1}^{4} \mathbf{W}_{i,m}\,x_{i,t-m}^{(8)} + \mathbf{w}_{\Delta t, i}\,\log(1 + \Delta t_{i,t-1})$$
  * `170` parâmetros por ID (`165` pesos + `5` vieses): para `85` IDs, consome **`~57,8 KB` em `float32`** (ou **`~28,9 KB` em `int16`**) — situando-se na **cache L2** (e não integralmente em L1 de 32 KB).
* **Variante 2b — MLP Causal (`33 -> 16 (ReLU) -> 5`):**
  * *Por ID:* `629` parâmetros $\times 85$ IDs $\approx$ **`213,9 KB` em `float32`** (**`~107 KB` em `int16`**, residente em **L2**).
  * *Compartilhada com Embedding de ID (`[Emb(c_i) || janela] -> 24 -> 5`):* `< 12 KB` totais (alternativa compacta caso se deseje residência em L1).
* **Escore no 5º byte:** $R_{\text{L2}}(i, t) = \max_{b \in \{0..4\}} |x_{t,b} - \hat{x}_{i,t,b}| / (\sigma_{\text{res}, i, b} + \epsilon)$, usando $\hat{x}_{i,t}^{(5)}$ pré-computado pós-`ALLOW` do quadro anterior.

### Nível 3 — *ID-Triggered KV-Cached Cross-ID Micro-Attention* (Hipótese Experimental Independente)
Para corrigir as duas limitações estruturais da atenção ingênua em janela fixa — **(i) invariância à permutação temporal** e **(ii) expulsão de IDs lentos relevantes por IDs de alta frequência em um FIFO curto de 16 mensagens** — a formulação do Nível 3 incorpora dois mecanismos explícitos:

1. **Tabela `KV-Cache` Indexada por Último Estado de Cada `CAN ID` (*Per-ID Latest-State Table*, $M_{\text{ctx}}$ slots) vs. FIFO:**
   * Em vez de um anel FIFO global de 16 quadros brutos (onde 2–3 IDs rápidos a cada `2 ms` expulsariam o último estado de velocidade ou marcha enviado há `20–50 ms`), a estrutura primária mantém **1 slot `(K_m, V_m, ts_ns_m)` para o último quadro aprovado de cada `CAN ID` ativo** (até $M_{\text{ctx}} \in \{32, 64, 85\}$ identificadores distintos; ex.: $64 \times 16 \times 2 \times 4\text{ B} = \mathbf{8\text{ KB}}$ em `float32`).
   * Assim, todos os subsistemas ativos do veículo permanecem visíveis no contexto *Cross-ID* independentemente da diferença de frequência entre mensagens! *(O anel FIFO puro de $L=16$ pode ser comparado como ablação).*
2. **Codificação Contínua de Idade Relativa nos Logits de Atenção (*Time-Decay Attention Bias*):**
   * Cada slot $m$ armazena o timestamp exato `ts_ns[m]` em que aquele estado foi observado, mantendo $k_m = W_K h_m$ e $v_m = W_V h_m$ 100% pré-computados pós-`ALLOW`.
   * Na chegada do `CAN ID` atual ($c_t$) no instante $t_{\text{now}}$ (Fase A), calcula-se a idade relativa $\Delta \tau_{t,m} = \max(0, t_{\text{now}} - \text{ts\_ns}[m])$ e injeta-se um viés temporal aprendível por cabeça ($\gamma_h > 0$, estilo *ALiBi* contínuo):
     $$e_{t,m}^{(h)} = \frac{\langle q_t^{(h)}, k_m^{(h)} \rangle}{\sqrt{d_h}} - \gamma_h \log\!\left(1 + \frac{\Delta \tau_{t,m}}{\tau_0}\right), \qquad \alpha_{t,m}^{(h)} = \text{softmax}_m\!\big(e_{t,m}^{(h)}\big)$$
   * Isso quebra a invariância à permutação com custo adicional de apenas $M_{\text{ctx}}$ subtrações escalares, informando à rede se o último quadro de `Velocidade` ocorreu há `2 ms` ou há `500 ms`!
   * **Custo computacional estimado (Fase A, $M_{\text{ctx}} = 32, d = 16, H = 2$):** `~1.800` MACs (hipótese de execução na faixa de poucos microssegundos em C `-O3`, paralelizada com os `80 µs` de chegada de `D0..D4`).

---

## 5. Sincronização Concorrente Consistente (*Seqlock*) e Estruturas C

Um simples `atomic_store/load` sobre um índice `head` **não** impede leituras rasgadas (*torn reads*) se a *thread* assíncrona sobrescrever `pred_next`, `ema_q8` ou um slot `(K, V)` enquanto a *thread* crítica do Estágio 1 estiver lendo o mesmo slot.

Para garantir **snapshots atômicos consistentes sem *mutex* bloqueante**, cada slot mutável utiliza um **`Seqlock` (`seq_ver` par/ímpar)**:
* **Escritor (Fase C assíncrona):** incrementa `seq_ver` para **ímpar** (`RELEASE`), escreve os dados do slot, e incrementa `seq_ver` para **par** (`RELEASE`).
* **Leitor (Fase A/B crítica):** lê `v1 = seq_ver` (`ACQUIRE`); se `v1` for ímpar (escrita em andamento) ou se após copiar os bytes `v2 = seq_ver` divergir de `v1`, tenta no máximo 2 releituras rápidas (nanossegundos) e, se ainda em contenção, aplica *fallback wait-free* seguro (ignora apenas aquele slot em atualização ou usa o detector estático `iForest_5F`, **nunca** travando o caminho crítico).

```c
// Slot da Cache 2 Particionada (4-Way Set-Associative) com Sufixo Vinculado
typedef struct {
    uint64_t key_prefix;      // (can_id << 40) | (D0..D4 packed)
    uint64_t expires_ns;      // expiração lazy monotônica em ns
    uint64_t committed_seq;   // número sequencial do quadro validado
    uint32_t suffix_u24;      // (D5 << 16) | (D6 << 8) | D7 para auditoria pós-EOF!
    uint16_t uses_left;       // cota opcional de revalidação
    uint8_t  ref_bit;         // Clock / LFU
    uint8_t  valid;
} Cache2Slot;

// Estado Temporal por CAN ID protegido por Seqlock + Ordenação Monotônica
typedef struct {
    uint32_t seq_ver;            // Seqlock: par = estável, ímpar = escrita em curso
    uint64_t last_committed_seq; // rejeita updates assíncronos fora de ordem!
    uint64_t last_valid_ns;
    uint32_t dt_mean_ns;
    uint32_t dt_std_ns;
    uint8_t  last_payload[8];
    uint16_t ema_q8[5];
    float    pred_next[5];       // Nível 2
    uint16_t warmup_count;
    uint8_t  has_pending_s2;     // sinaliza gap pendente no Estágio 2
} CanIdTemporalState;

// Tabela KV-Cache Cross-ID por Último Estado de cada ID (Nível 3, M_ctx <= 64)
typedef struct {
    uint32_t seq_ver[64];        // Seqlock individual por slot de CAN ID
    uint64_t frame_seq[64];      // garante commit monotônico por slot
    uint64_t ts_ns[64];          // timestamp exato para cálculo de idade relativa Δτ
    float    K[64][16];
    float    V[64][16];
    uint32_t active_mask_lo;     // bitmap de slots já inicializados (warm-up)
    uint32_t active_mask_hi;
} PerIdKVCache;
```

---

## 6. Protocolo Experimental, Instrumentação e Limites do Simulador (`Eixo 3`)

1. **Particionamento Cronológico Estrito em 3 Blocos (Sem `rng.shuffle`):**
   * **Bloco 1 (Treino Normal — 75% iniciais):** ajuste de `iForest`, parâmetros N1, Ridge AR/MLP N2 e Micro-Atenção N3;
   * **Bloco 2 (Calibração Cronológica *Held-Out* — 25% finais do normal):** ajuste de escalas $\sigma$ e quantis empíricos ($\alpha_{\text{soft}}, \alpha_{\text{hard}}$ com Bonferroni);
   * **Bloco 3 (Teste Cego Contínuo):** avaliação de segurança, disrupção e latência.
2. **Distinção Explícita entre `CAN ID` e ECU Física no Simulador CAN 2.0A:**
   * O confinamento de erros ISO 11898 (`TEC += 8`, *Error Passive* $>127$, *Bus-Off* $\ge 256$, recuperação após $128 \times 11$ bits recessivos) pertence fisicamente ao **controlador/ECU**, não ao `CAN ID`. Como traços públicos não fornecem mapeamento DBC ECU$\leftrightarrow$IDs, o rastreamento por `CAN ID` é reportado explicitamente como **abstração *proxy* experimental**, complementada por **análise de sensibilidade com agrupamento sintético de múltiplos IDs por ECU** (verificando se o compartilhamento de `TEC` altera as conclusões).
3. **Instrumentação de Tempo e Métricas Separadas de Prevenção vs. Exposição:**
   * Medição de latência em C com resolução de **nanossegundos** (`CLOCK_MONOTONIC_RAW`), reportando `P50`, `P95`, `P99`, `P99.9` e `Máximo`, além de ocupação real de memória em KB (código + parâmetros + caches).
   * Separação estrita entre: (i) *Prevenção Imediata Pré-EOF*, (ii) *Prevenção Subsequente pós-1º quadro*, (iii) *First-Frame Exposure (`FFE`)*, (iv) *Taxa Realizada de Disrupção Benigna* (global e pior `CAN ID` vs. $\alpha_{\text{alvo}}$) e (v) *Eventos de Bus-Off / Quadros Normais Perdidos*.
