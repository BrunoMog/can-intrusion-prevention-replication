# Especificação Matemática e Arquitetural — CAN-IPS `v2.0` (Revisão Final Pré-Marco 1)

**Branch:** `v2-research`  
**Documentos relacionados:**
* Roadmap faseado e questão de pesquisa: `docs/v2_roadmap.md`
* Revisão bibliográfica estruturada pós-2021: `docs/revisao_bibliografica_can_ips.md`

Este documento consolida o desenho arquitetural, o modelo de ameaça, as equações exatas, as estruturas em ISO C11 livres de *data race* (*SPSC Triple Buffering* e *Seqlock* sobre palavras atômicas), as restrições físicas do barramento CAN 2.0A (`500 kbps`) e o protocolo experimental cronológico para a evolução faseada `v2.0`.

> **Nota Metodológica sobre Estimativas de Desempenho:** Todos os valores em microssegundos e de residência em cache L1/L2 indicados abaixo constituem **hipóteses de projeto baseadas em contagem de operações e bytes**, devendo ser empiricamente aferidos na plataforma-alvo com temporizadores em nanossegundos (`CLOCK_MONOTONIC_RAW` / contadores de ciclos PMU), nunca presumidos a priori.

---

## 1. Modelo de Ameaça, Viabilidade Física e Linha do Tempo (`500 kbps`)

### 1.1 Modelo de Ameaça e Limites Informacionais por Camada
Considera-se um adversário conectado ao barramento CAN (via OBD-II, telemática ou ECU comprometida) capaz de injetar quadros forjados:
1. **Injeção com ID inédito ou payload fora de distribuição (*Fuzzing*, *Spoofing* bruto):** Alvo do filtro de ID e do detector estático `iForest_5F` (Nível 0).
2. **Inundação e *Replay* acelerado (*DoS*, *Replay* com $\Delta t \ll \mu_{\Delta t}$):** Alvo da guarda de cadência $\Delta t_i$ na chegada do `CAN ID`.
3. ***Replay* em cadência nominal ou desacelerada e *Masquerade*:** Um quadro legítimo antigo reproduzido exatamente no período esperado ($\Delta t \approx \mu_{\Delta t}$) **não** é detectável apenas pela guarda de cadência $\Delta t_i$. Sua detecção depende de inconsistência na evolução do payload (Níveis 1–2) ou de inconsistência *Cross-ID* com o estado recente dos demais subsistemas do veículo (Nível 3); caso o veículo esteja exatamente no mesmo regime estacionário do quadro regravado, o ataque permanece indistinguível sem autenticação criptográfica.
4. **Adulteração exclusiva do sufixo ($D_5, D_6, D_7$) preservando prefixo benigno $(c_t, D_0 \dots D_4)$:**
   * **Limite informacional intrínseco em $N=5$:** A 1ª ocorrência de um sufixo adulterado sob prefixo benigno (bem como *fuzzing* de sufixo inédito a cada quadro) **não** pode ser prevenida no 5º byte porque $D_5 \dots D_7$ ainda não foram transmitidos.
   * **Prevenção de reincidência pré-EOF pós-`D7`:** Uma vez confirmada pelo Estágio 2, a assinatura exata de 8 bytes `(CAN_ID, D0..D7)` é inserida em **`Cache2_BLOCK_FULL`** e consultada em $\mathcal{O}(1)$ **logo após `D7`** (dentro da janela nominal de `38 µs` antes do `EOF`), prevenindo pré-EOF todas as repetições exatas daquele quadro malicioso sem bloquear prefixos legítimos. *(Como ablação opcional pós-Marco 1, avalia-se também `iForest_8F` quantizado dentro de $T_{\text{code\_budget}}(N=8)$).*

### 1.2 Restrição Crítica da Interface Física de Hardware (`MCP2515` vs. Captura Bit a Bit)
Um quadro CAN 2.0A padrão ($\text{DLC}=8$) possui 108 bits nominais ($216\,\mu\text{s}$ a `500 kbps`, $T_{\text{bit}} = 2\,\mu\text{s}$, sem *bit stuffing*):
* **SOF + ID (11b) + Controle/DLC:** `19 bits` ($38\,\mu\text{s}$).
* **Primeiros 5 bytes ($D_0 \dots D_4$):** `40 bits` ($80\,\mu\text{s}$).
* **Sufixo de dados ($D_5 \dots D_7$):** `24 bits` ($48\,\mu\text{s}$).
* **CRC (15b) + Delim (1b) + ACK (2b) + EOF (7b):** `25 bits` ($50\,\mu\text{s}$).

Descontando os `6 bits` ($12\,\mu\text{s}$) do *Active Error Flag*, há dois orçamentos nominais no fio e seus correspondentes orçamentos reais de software:
$$T_{\text{code\_budget}}(N=5) = 86\,\mu\text{s} - \big(T_{\text{rx\_decode}} + T_{\text{io/ipc}} + T_{\text{tx\_prop}} + T_{\text{os\_jitter}}\big)$$
$$T_{\text{code\_budget}}(N=8,\;\text{pós-}D_7) = 38\,\mu\text{s} - \big(T_{\text{rx\_decode}} + T_{\text{io/ipc}} + T_{\text{tx\_prop}} + T_{\text{os\_jitter}}\big)$$

> **Bloqueador de Hardware Identificado (`MCP2515` SPI convencional):** O controlador `MCP2515` (citado no artigo-base de 2021) transfere o quadro do *Message Assembly Buffer (MAB)* para `RXB0`/`RXB1` e gera interrupção SPI **somente após o `EOF`**, além de não oferecer comando SPI para injetar 6 bits dominantes arbitrários no meio de um quadro alheio.  
> Assim, uma bancada física real (`v1.1`/`v2.0`) exige **desserialização bit a bit direta do pino `CAN_RX` do transceptor (`MCP2551`/`TJA1050`)** (*bit unstuffing* em tempo real) e **acionamento direto de `CAN_TX` por 6 tempos de bit ($12\,\mu\text{s}$)** via PIO (`RP2040`/`RP2350`, com precedente em `can2040`), MCU dedicado ou CPLD/FPGA. Adicionalmente, executar a inferência inteira dos Níveis 0–1 **localmente no mesmo MCU/PIO** elimina o salto $T_{\text{io/ipc}}$ até uma Raspberry Pi 4 no caminho crítico.

### 1.3 Linha do Tempo em Quatro Marcos Causais

```
SOF ─[38us]─▶ FIM ID+DLC ─[80us]─▶ FIM D4 (N=5) ─[48us]─▶ FIM D7 (N=8) ─[<=38us]─▶ EOF ──▶ PÓS-EOF (Assíncrono)
                 │                     │                      │                                  │
           FASE A (Pré-D0)      FASE B1 (Pré-EOF N=5)   FASE B2 (Pré-EOF pós-D7)          FASE C (Assíncrona)
           • Filtro ID (2 modos)• Cache2_ALLOW /        • Auditoria O(1) sufixo           • Worker_Stage2 (8B)
           • Guarda Δt_i          Cache2_BLOCK_PREFIX     (revogação imediata)              em fila limitada Q_max
           • Read TripleBuf     • S_static + S_temp     • Lookup O(1) em                  • Commit monotônico
           • Nível 3: Query q_t • 3 Zonas (Modos A / B)   Cache2_BLOCK_FULL (8B)            (seq > last_committed)
```

#### Fase A — Chegada do `CAN ID` (`~80 µs` antes do 5º byte)
1. **Política de Identificadores em Dois Modos (Configurável vs. *Plug-and-Play*):**
   Usando o bitmap `id_seen[256]` (`256 bytes`):
   * **Modo Provisionado (Rede Conhecida):** $\text{seen}(c_t) = 0 \implies$ `HARD_BLOCK` imediato.
   * **Modo Aberto (*Plug-and-Play* sem DBC — padrão):** $\text{seen}(c_t) = 0 \implies$ **não** bloqueia cegamente na Fase A; marca o quadro como `SOFT_SUSPECT` e delega ao detector global (`iForest_5F` / `9F_Global`), preservando IDs legítimos raros (diagnóstico, modos de falha).
2. **Guarda Temporal de Cadência $\Delta t_i$ ($\mathcal{O}(1)$):**
   Com relógio monotônico inteiro (`ts_ns`), para `CAN ID` conhecido com último carimbo confirmado `last_valid_ns`:
   $$\Delta t_i = t_{\text{atual}} - t_{\text{último válido}}(i), \qquad R_{\Delta t}(i, t) = \max\!\left(0,\; \frac{\mu_{\Delta t, i} - \Delta t_i}{\sigma_{\Delta t, i} + \epsilon_{\Delta t}}\right)$$
   *(Note-se que $R_{\Delta t}$ é unilateral — penaliza apenas intervalos anormalmente curtos $\Delta t_i < \mu_{\Delta t, i}$ típicos de *DoS*/*Replay* acelerado; lacunas maiores $\Delta t_i > \mu_{\Delta t, i}$ decorrentes de quadros pendentes no Estágio 2 não geram penalidade em $R_{\Delta t}$, sendo tratadas separadamente em `L1`/`L2` via `pending_s2_count`).*

---

## 2. Semântica Física dos Modos A/B, Caches Seguras ao Sufixo e Ordenação Assíncrona

### 2.1 Semântica Física CAN 2.0A da Política de Três Zonas (Modo A vs. Modo B)
Em um barramento CAN 2.0A real, **injetar um *Active Error Flag* após `D4` interrompe imediatamente a transmissão do quadro no fio — os bytes `D5..D7` nunca chegam a ser transmitidos naquela tentativa**. Portanto, não é fisicamente possível abortar um quadro inédito em `D4` e, ao mesmo tempo, alimentar o Estágio 2 com os 8 bytes completos daquele mesmo quadro.

Por isso, a `v2.0` define dois regimes operacionais **fisicamente realizáveis e distintos**:
* **Zona `HARD_ANOMALY` ($s_1 < \tau_{\text{hard}}$) e `Modo A` (*Hard-Block* Estrito, Tolerância Zero):**
  * Injeta *Active Error Flag* imediatamente após `D4` (`FFE = 0`), **sem depender de confirmação de 8 bytes pelo Estágio 2** (pois `D5..D7` foram abortados no fio).
  * Reservado a anomalias severas (`HARD_ANOMALY`) ou a IDs críticos de atuação/comando que exigem exposição zero; exige calibração ultra-conservadora de $\tau_{\text{hard}}$ para manter o risco de `Bus-Off` próximo de zero.
  * *(Nota de simulação: no simulador offline da `v1.0`, o acesso aos 8 bytes após bloqueio em `D4` constituía uma idealização de oráculo; na `v2.0`, o simulador aplica estritamente a semântica física do fio, ocultando `D5..D7` do Estágio 2 sempre que o quadro for abortado em `D4`!)*
* **Zona `SOFT_SUSPECT` ($\tau_{\text{hard}} \le s_1 < \tau_{\text{safe}}$) sob `Modo B` (`Shadow-Verify`):**
  * **Único modo fisicamente compatível com auditoria de 8 bytes pelo Estágio 2 em quadros inéditos:** permite que o **1º quadro isolado** na zona cinzenta conclua a transmissão até o `EOF` (sem gerar `TEC += 8`), capturando `D5..D7` reais do fio para o `Worker_Stage2`.
  * **Transparência no Modelo de Segurança:** O Modo B atua como **detecção no 1º quadro + prevenção pré-EOF a partir do 2º quadro** (via `Cache2_BLOCK_PREFIX` ou `Cache2_BLOCK_FULL`). A avaliação separa obrigatoriamente: (i) *Prevenção Imediata Pré-EOF*, (ii) *Prevenção de Rajada Subsequente* e (iii) *Exposição de Primeiro Quadro (`First-Frame Exposure — FFE`)*.

### 2.2 Particionamento em Três Tabelas de Cache 2 (Prefixo vs. Quadro Completo Pós-`D7`)
Para eliminar tanto o *bypass* irrestrito da `Cache2_ALLOW` quanto a recorrência de ataques exclusivos no sufixo sem bloquear prefixos legítimos, a `Cache 2` divide-se em **três tabelas estáticas de capacidade fixa**:

1. **`Cache2_ALLOW` (Prefixo + Sufixo Vinculado, consultada na Fase B1 e auditada na Fase B2):**
   * Armazena o prefixo $P = (c_t, D_0 \dots D_4)$ **vinculado** ao sufixo completo validado $S_{\text{aprov}} = (D_5, D_6, D_7)$, além de `expires_ns` e `uses_left`.
   * **Na Fase B1 (após `D4`):** se $P$ acerta `Cache2_ALLOW` e a guarda $\Delta t_i$ é satisfeita, suprime o bloqueio do Estágio 1 (evitando `TEC += 8` em falsos positivos repetidos de `iForest_5F`) e marca `VERIFY_SUFFIX_AT_D7`.
   * **Na Fase B2 (logo após `D7`, $\mathcal{O}(1)$ dentro dos `38 µs` pré-EOF):** compara $S_{\text{rx}}$ com $S_{\text{aprov}}$. Se $S_{\text{rx}} \ne S_{\text{aprov}}$, a entrada `Cache2_ALLOW` é **imediatamente revogada** e o quadro completo é despachado com prioridade ao `Worker_Stage2`. *(Não injeta Error Flag automaticamente nessa 1ª divergência para não bloquear contadores legítimos de aplicação em `D5..D7`, delegando o veredito ao Estágio 2 — opcionalmente configurável como bloqueio imediato pós-`D7` em IDs estáticos sem contador).*
2. **`Cache2_BLOCK_PREFIX` (Prefixos Anômalos, consultada na Fase B1 após `D4`):**
   * Indexada por $P = (c_t, D_0 \dots D_4)$. **Só admite inserção quando o próprio prefixo $P$ violou o Estágio 1 ($S_{\text{static}}$ ou $S_{\text{temp}}$) E o quadro completo foi confirmado como `BLOCK` pelo Estágio 2.**
   * Bloqueia pré-EOF já no 5º byte (`86 µs` nominais) qualquer repetição de rajada do prefixo malicioso.
3. **`Cache2_BLOCK_FULL` (Assinaturas de 8 Bytes, consultada na Fase B2 após `D7`):**
   * Tabela compacta indexada pelos **8 bytes completos `(CAN_ID, D0..D7)`** (via hash 64-bit / `4-Way Set-Associative`).
   * **Admissão:** quando um quadro possui prefixo $P$ benigno (ou compartilhado com tráfego normal) e o Estágio 2 confirma anomalia restrita ao sufixo $S_{\text{rx}}$, o sistema **não** insere $P$ em `Cache2_BLOCK_PREFIX`, mas insere a tupla exata `(CAN_ID, D0..D7)` em **`Cache2_BLOCK_FULL`**.
   * **Atuação pré-EOF na Fase B2 (após `D7`):** uma consulta $\mathcal{O}(1)$ (~`100–200 ns` em C, muito abaixo de $T_{\text{code\_budget}}(N=8)$) identifica qualquer reincidência exata de `(P, S_bad)` e aciona o *Active Error Flag* **antes do `EOF`**, prevenindo ataques repetidos no sufixo sem jamais bloquear quadros legítimos `(P, S_legit)`!

### 2.3 Ordenação Monotônica, Múltiplos Quadros Pendentes e Fila Limitada (*Backpressure*)
Para manter determinismo quando quadros chegam mais rápido que a conclusão do `Worker_Stage2`:
1. **Número de Sequência Global Monotônico (`uint64_t frame_seq`):** Atribuído na chegada de cada quadro (`1, 2, 3, ...`).
2. **Regra de *Commit* Monotônico (`seq > last_committed_seq`) e Política Explícita para Quadros Tardios:**
   * Se o Estágio 2 aprovar tardiamente `seq_1` após um quadro mais recente `seq_2 > seq_1` já ter atualizado o estado temporal daquele ID, o veredito tardio **atualiza apenas `Cache2_ALLOW`**, sendo **intencionalmente descartado para mutação de estado temporal** (evitando retrocesso de `last_valid_ns`, `EMA` ou janelas `AR` sem exigir buffers complexos de *rollback*/*replay* em tempo real).
   * Toda ocorrência desse descarte é contabilizada na métrica auditável `late_s2_state_skips`.
3. **Contador de Pendências por ID (`uint16_t pending_s2_count`):**
   * Substitui um indicador booleano simples por um contador exato (incrementado ao enfileirar quadro do ID $i$ no Estágio 2 e decrementado na conclusão).
   * Quando `pending_s2_count > 0` na chegada de um quadro subsequente do ID $i$, o cálculo de `L1`/`L2` sabe que o salto desde `last_valid_ns` cobre $g = 1 + \text{pending\_s2\_count}$ passos nominais (escalando a tolerância de variação de payload por $\sqrt{g}$ ou sinalizando `gap_steps = g`), evitando falsos positivos espúrios causados por quadros benignos ainda em análise.
4. **Fila Limitada do Estágio 2 com *Fail-Closed* sob Saturação:**
   * A fila de entrada do `Worker_Stage2` possui capacidade estática fixa $Q_{\max}$ (ex.: `64` ou `128` *slots*, deduplicados pela `Cache 1`).
   * Sob fila cheia (`queue_count == Q_max`), o Coordenador **nunca bloqueia nem degrada para `ALLOW`**: todo novo `SOFT_SUSPECT` reverte deterministicamente para **`BLOCK` imediato (*Fail-Closed*)**, registrando `stage2_queue_drops`.

---

## 3. Calibração Empírica Cronológica de Risco e Formulação Operacional do ACI

Em séries temporais automotivas, autocorrelação e mudanças de regime operacional (marcha lenta, aceleração urbana, rodovia) **violam a hipótese de permutabilidade (*exchangeability*)** do *Split Conformal* clássico. Portanto:

1. **Definição Explícita do Risco Alvo e Medição Ponta a Ponta:**
   * O objetivo primário é a **taxa de disrupção benigna por quadro legítimo** ($\text{FPR}_{\text{e2e}} = \mathbb{P}(\text{bloqueio efetivo} \mid \text{quadro benigno})$), monitorada **globalmente** e no **pior `CAN ID`** — distinta da *False Discovery Rate* ($\text{FDR} = \mathbb{P}(\text{quadro benigno} \mid \text{alerta})$).
   * Como a taxa final de bloqueios depende não apenas dos limiares do detector, mas também de `Cache2_ALLOW`, `Cache2_BLOCK_*`, Modos A/B e saturação da fila $Q_{\max}$, os limiares calibrados são **sempre validados pela taxa ponta a ponta da arquitetura completa** no bloco de calibração e no bloco de teste.
2. **Calibração Estática Cronológica (Padrão Obrigatório do Marco 1):**
   * No bloco cronológico reservado $\mathcal{D}_{\text{cal}}$, extraem-se os quantis empíricos de não-conformidade para $m$ escores ($S_{\text{static}}, S_{\text{temp}}, R_{\Delta t}$) com correção conservadora de Bonferroni ($\alpha_{\text{hard}}/m$ e $\alpha_{\text{soft}}/m$). Trata-se de **calibração empírica cronológica**, sem reivindicar garantia teórica *distribution-free* sob mudança de regime.
3. **Variante Experimental Opcional — *Proxy-Feedback ACI* (Pós-Marco 1):**
   * O ACI clássico (Gibbs & Candès) exige um indicador $\text{err}_t \in \{0, 1\}$ atualizado **ao longo da sequência de quadros** — atualizar somente quando ocorre um falso positivo faria $\alpha_t$ decair monotonicamente até o limite inferior ($\alpha_{\text{alvo}} - 1 < 0$).
   * Para testar adaptação online de forma matematicamente bem posta, define-se o **ACI com *Proxy-Feedback* sobre quadros não-ataque**:
     * A atualização é executada em **todo quadro $t$ não confirmado como ataque (`BLOCK`) pelo Estágio 2** (excluindo ataques confirmados para que rajadas reais não distorçam o limiar);
     * Define-se o indicador *proxy* $\widehat{\text{err}}_t = 1$ se o Estágio 1 gerou alerta e o Estágio 2 o reclassificou como benigno (`ALLOW`), e $\widehat{\text{err}}_t = 0$ caso o Estágio 1 tenha liberado o quadro diretamente (`ALLOW`);
     * Atualiza-se $\alpha_{t+1} = \operatorname{clamp}\big(\alpha_t + \gamma(\alpha_{\text{alvo}} - \widehat{\text{err}}_t),\; \alpha_{\min},\; \alpha_{\max}\big)$.
   * Declara-se explicitamente que $\widehat{\text{err}}_t$ usa o Estágio 2 como **oráculo *proxy* imperfeito** (assumindo alta precisão do Estágio 2 sobre quadros benignos) e avalia-se empiricamente se o controlador reduz a deriva de $\text{FPR}_{\text{e2e}}$ sob troca de regime de condução (e, em paralelo, compara-se com um controlador de `FDR` sobre alertas).

---

## 4. Especificação Revisada da Escada de Ablação (Níveis 0 $\to$ 3)

### Nível 0 — `iForest_5F` Quantizado em Inteiros (*Aproximação Controlada*)
* **Comparações de atributo exatas em `uint8_t`:** Para $x_b \in \{0,\dots,255\}$, $x_b / 255 \le p \iff x_b \le \lfloor 255 \cdot p \rfloor$ preserva exatamente o caminho de decisão nas árvores.
* **Quantização de profundidade das folhas (aproximação):** Como a profundidade efetiva soma o nível da folha ao termo harmônico fracionário $c(n_{\text{leaf}})$, quantizar $d_\ell^{\text{q}} = \text{round}(256 \cdot d_\ell)$ em `uint16_t` (Q8.8) e eliminar `exp2()` por monotonicidade ($R_{\text{static}} = -\sum_t d_{\ell(t)}^{\text{q}}$) é uma **aproximação numérica controlada**.
* **Verificação em Duas Partes:** Comprovar separadamente (1) paridade exata de caminho de ramos em `uint8_t`; e (2) erro máximo de quantização e taxa de inversão decisória (*flip rate*) frente a `float64`, incluindo amostras próximas à fronteira ($|\text{score} - \text{offset}| \to 0$).

### Nível 1 — Estatísticas Incrementais Multi-Escala por `CAN ID` ($\mathcal{O}(1)$)
Para cada `CAN ID` conhecido (`slot` $\in [0, M_{\text{ids}}-1]$) e byte $b \in \{0..4\}$:
$$\mu_{i,t}^{(b)} = (1 - \lambda)\,\mu_{i,t-1}^{(b)} + \lambda\,x_{i,t}^{(b)}, \qquad \lambda \in \left\{\frac{1}{16}, \frac{1}{32}\right\}$$
$$R_{\text{L1}}(i, t) = \max_{b \in \{0..4\}} \left(\frac{|x_{t,b} - x_{i,t-1}^{(b)}|}{\sqrt{g}\,\sigma_{\Delta, i, b} + \epsilon}\right) + \beta \cdot \frac{1}{5}\sum_{b=0}^{4} \frac{|x_{t,b} - \mu_{i,t-1}^{(b)}|}{\sigma_{\text{ema}, i, b} + \epsilon}, \qquad \epsilon = 0{,}5$$
onde $g = 1 + \text{pending\_s2\_count}$ ajusta a escala do salto quando há quadros benignos pendentes no Estágio 2.
* **Pegada de memória:** `~64 B`/ID $\times 85 \approx 5{,}4\text{ KB}$ (cópia única) $\to$ **`~16,3 KB` com *SPSC Triple Buffering*** (residente em L1D de 32 KB).
* **Ressalva Científica (Multimodalidade):** Sinais CAN exibem múltiplos regimes normais; uma única EMA e $\sigma$ por ID podem sofrer picos em manobras abruptas — motivando a Política de 3 Zonas e a comparação contra os Níveis 2 e 3.

### Nível 2 — Preditor Causal Pré-Computado entre Frames (`AR(k=4)` / `Micro-MLP`)
* **Variante 2a — `AR(k=4)` Linear por `CAN ID` (*Ridge Regression*):**
  $$\hat{x}_{i,t}^{(5)} = \mathbf{b}_i + \sum_{m=1}^{4} \mathbf{W}_{i,m}\,x_{i,t-m}^{(8)} + \mathbf{w}_{\Delta t, i}\,\log(1 + \Delta t_{i,t-1})$$
  * `170` parâmetros por ID (`5 × (4×8 + 1 + 1)` = `165` pesos + `5` vieses): para `85` IDs, consome **`~57,8 KB` em `float32`** (ou **`~28,9 KB` em `int16`**) — residente na **cache L2**.
* **Variante 2b — `Micro-MLP` Causal (`33 -> 16 (ReLU) -> 5`):**
  * *Por ID:* `629` parâmetros $\times 85$ IDs $\approx$ **`213,9 KB` em `float32`** (**`~107 KB` em `int16`**, residente em **L2**).
  * *Compartilhada com Embedding de ID (`[Emb(c_i) || janela] -> 24 -> 5`):* `< 12 KB` totais (alternativa compacta em L1).
* **Escore no 5º byte:** $R_{\text{L2}}(i, t) = \max_{b \in \{0..4\}} |x_{t,b} - \hat{x}_{i,t,b}| / (\sqrt{g}\,\sigma_{\text{res}, i, b} + \epsilon)$, usando $\hat{x}_{i,t}^{(5)}$ pré-computado pós-`ALLOW`.

### Nível 3 — *ID-Triggered KV-Cached Cross-ID Micro-Attention* (Hipótese Experimental Independente)
Para corrigir invariância à permutação, diluição por IDs rápidos e persistência de estados obsoletos:
1. **Tabela `KV-Cache` por Último Estado de Cada ID (`PerIdKVCache`, $M_{\text{ctx}} \in \{32, 64\}$) vs. FIFO-16 (ablação):**
   * Mantém 1 slot `(frame_seq, ts_ns, K, V)` para o último quadro aprovado de cada `CAN ID` ativo.
2. **Causalidade Explícita e Máscara de Expiração por Idade Máxima ($T_{\max}$):**
   * Ao consultar a tabela na Fase A para um quadro atual com `(seq_t, t_now)`, cada slot $m$ é lido do seu *SPSC Triple Buffer* individual (garantindo consistência intra-slot sem trava global) e **só participa da atenção se satisfizer simultaneamente**:
     $$\text{active}(m) = 1 \;\land\; \text{slot}_m.\text{frame\_seq} < \text{seq}_t \;\land\; 0 \le \Delta \tau_{t,m} \le T_{\max}(m)$$
     onde $\Delta \tau_{t,m} = t_{\text{now}} - \text{slot}_m.\text{ts\_ns}$ e $T_{\max}(m) = \min\big(T_{\text{cap}},\; \kappa \cdot \mu_{\Delta t, m}\big)$ (ex.: $\kappa = 5$, $T_{\text{cap}} = 500\,\text{ms}$). Slots que violem essa condição recebem $e_{t,m}^{(h)} = -\infty$ antes do `softmax`, impedindo que IDs silenciosos há segundos contaminem a atenção.
   * **Viés contínuo de idade relativa nos logits válidos:**
     $$e_{t,m}^{(h)} = \frac{\langle q_t^{(h)}, k_m^{(h)} \rangle}{\sqrt{d_h}} - \gamma_h \log\!\left(1 + \frac{\Delta \tau_{t,m}}{\tau_0}\right), \qquad \alpha_{t,m}^{(h)} = \text{softmax}_m\!\big(e_{t,m}^{(h)}\big)$$
3. **Orçamento Completo de Memória e Custo Computacional por Tamanho de Contexto (`d = 16, H = 2`):**

| Configuração ($M_{\text{ctx}}$) | Tabela Base (`K,V` + `ts_ns` + `frame_seq` + metadados) | Com *Triple Buffering* (3×) | Pesos do Modelo (`Emb`, `W_Q/K/V`, MLP) | Operações na Fase A (MACs + não-lineares) |
| :--- | :---: | :---: | :---: | :--- |
| **$M_{\text{ctx}} = 32$** | `~4,8 KB` (`float32`) | `~14,6 KB` (`float32`) / `~7,7 KB` (`int16`) | `~2,5–4,0 KB` | **`~1.600–1.950` MACs** + `64` ops `log`/`exp` (ou LUT) |
| **$M_{\text{ctx}} = 64$** | `~9,5 KB` (`float32`) | `~29,2 KB` (`float32`) / `~15,4 KB` (`int16`) | `~2,5–4,0 KB` | **`~2.640–2.980` MACs** + `128` ops `log`/`exp` (ou LUT) |

---

## 5. Sincronização Concorrente Livre de *Data Race* em ISO C11

No modelo de memória **ISO C11 (`ISO/IEC 9899:2011 §5.1.2.4`)**, um *Seqlock* ingênuo que lê campos não atômicos (`float`, `uint64_t`) concorrentemente com um escritor constitui formalmente uma *data race* (**Comportamento Indefinido — UB**), mesmo que o leitor descarte o resultado ao detectar alteração em `seq_ver` (Boehm, 2012).

Para eliminar qualquer UB em C11 preservando determinismo no caminho crítico (padrão SPSC: 1 escritor na Fase C, 1 leitor nas Fases A/B), a `v2.0` adota dois mecanismos estritamente conformes ao padrão C11:

### 5.1 *SPSC Triple Buffering* (Estritamente *Wait-Free* $\mathcal{O}(1)$) para Estado Temporal e `PerIdKVCache`
Cada ID (e cada slot do Nível 3) possui 3 buffers imutáveis durante leitura (`buf[3]`), coordenados por um único byte `_Atomic uint8_t ready_idx` (verificado em compilação via `_Static_assert(ATOMIC_CHAR_LOCK_FREE == 2, ...)`):
* **Invariante:** Os índices `{write_idx, ready_idx & 0x03, read_idx}` formam sempre uma permutação disjunta de `{0, 1, 2}` — leitor e escritor **nunca** acessam o mesmo buffer simultaneamente, permitindo leituras e escritas em campos comuns sem *data race*!
* **Escritor (Fase C):** escreve em `buf[write_idx]` e publica com `prev = atomic_exchange_explicit(&ready_idx, write_idx | 0x80u, memory_order_acq_rel); write_idx = prev & 0x03u;`.
* **Leitor (Fase A/B):** se `atomic_load_explicit(&ready_idx, memory_order_relaxed) & 0x80u`, troca com `got = atomic_exchange_explicit(&ready_idx, read_idx, memory_order_acq_rel); read_idx = got & 0x03u;` e lê `buf[read_idx]` diretamente — **0 retentativas, 0 bloqueios, estritamente *wait-free* $\mathcal{O}(1)$ em qualquer arquitetura**.

### 5.2 *Seqlock* C11 sobre Palavras Atômicas (Boehm, 2012) para *Slots* Compactos da `Cache 2`
Para tabelas maiores (`256`–`2048` *slots* em `Cache2_ALLOW`, `Cache2_BLOCK_PREFIX` e `Cache2_BLOCK_FULL`), onde triplicar a memória prejudicaria a localidade de cache, cada *slot* armazena seu conteúdo empacotado em um array `_Atomic uint32_t words[W]` com `_Static_assert(ATOMIC_INT_LOCK_FREE == 2, ...)`:
* **Escritor:** grava `seq_ver` ímpar (`relaxed`) + `atomic_thread_fence(memory_order_release)`, grava cada `words[j]` com `atomic_store_explicit(..., memory_order_relaxed)` e conclui com `atomic_store_explicit(&seq_ver, v + 2, memory_order_release)`.
* **Leitor:** lê `v1 = atomic_load_explicit(&seq_ver, memory_order_acquire)` (se ímpar, até 2 tentativas); copia `words[j]` com `atomic_load_explicit(..., memory_order_relaxed)`; executa `atomic_thread_fence(memory_order_acquire)`; relê `v2 = atomic_load_explicit(&seq_ver, memory_order_relaxed)`; aceita o snapshot somente se `v1 == v2`, aplicando *miss* determinístico seguro caso haja contenção. Como todos os acessos concorrentes aos dados são atômicos C11, **não existe *data race* nem UB**.

```c
#include <stdatomic.h>
#include <stdint.h>

_Static_assert(ATOMIC_CHAR_LOCK_FREE == 2, "Wait-free atomic uint8_t required");
_Static_assert(ATOMIC_INT_LOCK_FREE  == 2, "Lock-free atomic uint32_t required");

// Estado Temporal por CAN ID (acessado exclusivamente via SPSC Triple Buffer)
typedef struct {
    uint64_t last_committed_seq; // rejeita updates assíncronos fora de ordem
    uint64_t last_valid_ns;
    uint32_t dt_mean_ns;
    uint32_t dt_std_ns;
    uint8_t  last_payload[8];
    uint16_t ema_q8[5];
    float    pred_next[5];       // Nível 2 (AR k=4 / MLP)
    uint16_t warmup_count;
    uint16_t pending_s2_count;   // contador exato de quadros pendentes no Estágio 2
} CanIdTemporalState;

typedef struct {
    CanIdTemporalState buf[3];
    _Atomic uint8_t    ready_idx; // bits [1:0] = índice publicado; bit 7 = NEW_DATA
    uint8_t            write_idx; // exclusivo do escritor
    uint8_t            read_idx;  // exclusivo do leitor
} CanIdTripleBuf;

// Slot da Cache 2 compatível com ISO C11 (Seqlock sobre palavras atômicas de 32 bits)
typedef struct {
    _Atomic uint32_t seq_ver;    // par = estável, ímpar = escrita em curso
    _Atomic uint32_t words[7];   // empacota key_prefix/key_full, expires_ns, suffix_u24, flags
} Cache2AtomicSlot;

// Slot individual da Tabela KV-Cache Cross-ID (Nível 3, M_ctx <= 64) via Triple Buffer
typedef struct {
    uint64_t frame_seq;          // verificado contra frame_seq < seq_t (causalidade)
    uint64_t ts_ns;              // verificado contra (t_now - ts_ns) <= T_max_age
    float    K[16];
    float    V[16];
    uint8_t  active;
} KvSlotPayload;

typedef struct {
    KvSlotPayload   buf[3];
    _Atomic uint8_t ready_idx;
    uint8_t         write_idx;
    uint8_t         read_idx;
} PerIdKvTripleSlot;
```

---

## 6. Protocolo Experimental, Instrumentação e Limites do Simulador (`Eixo 3`)

1. **Particionamento Cronológico Estrito em 3 Blocos (Sem `rng.shuffle`):**
   * **Bloco 1 (Treino Normal — 75% iniciais):** ajuste de `iForest`, parâmetros N1, `AR(k=4)`/MLP N2 e Micro-Atenção N3;
   * **Bloco 2 (Calibração Cronológica *Held-Out* — 25% finais do normal):** ajuste de escalas $\sigma$ e quantis empíricos ($\alpha_{\text{soft}}, \alpha_{\text{hard}}$ com Bonferroni) e validação da taxa de disrupção **ponta a ponta** do sistema completo;
   * **Bloco 3 (Teste Cego Contínuo):** avaliação de prevenção, exposição, disrupção e latência.
2. **Semântica Física Fiel no Simulador CAN 2.0A e Distinção `CAN ID` vs. ECU Física:**
   * O simulador `v2.0` respeita a semântica física do fio: quadros abortados por *Active Error Flag* após `D4` **não expõem `D5..D7`** ao `Worker_Stage2`.
   * O confinamento de erros ISO 11898 (`TEC += 8`, *Error Passive* $>127$, *Bus-Off* $\ge 256$, recuperação após $128 \times 11$ bits recessivos) pertence fisicamente à **ECU**. Como traços públicos não incluem mapeamento DBC ECU$\leftrightarrow$IDs, o rastreamento por `CAN ID` é reportado como ***proxy* experimental**, complementado por **análise de sensibilidade com agrupamento sintético de múltiplos IDs por ECU**.
3. **Instrumentação de Tempo e Métricas Auditáveis:**
   * Latência medida em C com `CLOCK_MONOTONIC_RAW` (nanossegundos), reportando `P50`, `P95`, `P99`, `P99.9` e `Máximo`, além da memória total em KB (código + parâmetros + *triple buffers* + caches).
   * Separação obrigatória de: (i) *Prevenção Imediata Pré-EOF*, (ii) *Prevenção Subsequente pós-1º quadro* (prefixo em `D4` e quadro completo pós-`D7`), (iii) *First-Frame Exposure (`FFE`)*, (iv) *Taxa Realizada de Disrupção Benigna ponta a ponta* (global e pior `CAN ID` vs. $\alpha_{\text{alvo}}$), (v) *Contadores operacionais* (`stage2_queue_drops`, `late_s2_state_skips`) e (vi) *Eventos de Bus-Off / Quadros Normais Perdidos*.
