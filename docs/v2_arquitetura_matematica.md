# Especificação Matemática e Arquitetural — CAN-IPS `v2.0` (Consolidada — Marcos 1, 2 e 3)

**Branch / Tag:** `main` (tag `v2.0`, originada na branch `v2-research`)  
**Status:** Arquitetura `v2.0` implementada, auditada e congelada em ambiente de pesquisa (Marcos 1, 2 e 3).  
**Documentos relacionados:**
* Resumo executivo da pesquisa (`v2.0`): `docs/v2_resumo_executivo.md`
* Roadmap faseado e registros empíricos: `docs/v2_roadmap.md`
* Especificação e contratos do Marco 3: `docs/marco3_spec.md`
* Revisão bibliográfica estruturada pós-2021: `docs/revisao_bibliografica_can_ips.md`

Este documento consolida o desenho arquitetural, o modelo de ameaça, as equações exatas, as estruturas em ISO C11 livres de *data race* (*SPSC Triple Buffering* e *Seqlock* sobre palavras atômicas), as restrições físicas do barramento CAN 2.0A (`500 kbps`), o protocolo experimental cronológico e os resultados empíricos auditados dos Marcos 1, 2 e 3.

> **Nota Metodológica sobre Desempenho C vs. Sistema Completo:** Todas as latências de componentes críticos (`L0`, `L1`, `Caches C11`, lookup isolado `D7 BLOCK_FULL`, `L2` e `L3`) foram aferidas em C com `CLOCK_MONOTONIC_RAW` em Linux não-RT. Essas medições validam o custo das rotinas C isoladas, **não** constituem garantia formal de WCET do sistema completo em hardware (incluindo captura bit a bit, comunicação entre threads, preempção do SO e atuação física em `CAN_TX`), reservada à trilha `v1.1`.

---

## 1. Modelo de Ameaça, Viabilidade Física e Linha do Tempo (`500 kbps`)

### 1.1 Modelo de Ameaça e Limites Informacionais por Camada
Considera-se um adversário conectado ao barramento CAN (via OBD-II, telemática ou ECU comprometida) capaz de injetar quadros forjados:
1. **Injeção com ID inédito ou payload fora de distribuição (*Fuzzing*, *Spoofing* bruto):** Alvo do filtro de ID e do detector estático `iForest_5F` (Nível 0).
2. **Inundação e *Replay* acelerado (*DoS*, *Replay* com $\Delta t \ll \mu_{\Delta t}$):** Alvo da guarda de cadência $\Delta t_i$ na chegada do `CAN ID`.
3. ***Replay* em cadência nominal ou desacelerada e *Masquerade*:** Um quadro legítimo antigo reproduzido exatamente no período esperado ($\Delta t \approx \mu_{\Delta t}$) **não** é detectável apenas pela guarda de cadência $\Delta t_i$. Sua detecção depende de inconsistência na evolução do payload (Níveis 1–2) ou de inconsistência *Cross-ID* com o estado recente dos demais subsistemas do veículo (Nível 3); caso o veículo esteja exatamente no mesmo regime estacionário do quadro regravado, o ataque permanece indistinguível sem autenticação criptográfica.
4. **Adulteração exclusiva do sufixo ($D_5, D_6, D_7$) preservando prefixo benigno $(c_t, D_0 \dots D_4)$:**
   * **Limite informacional intrínseco em $N=5$:** A 1ª ocorrência de um sufixo adulterado sob prefixo benigno (bem como *fuzzing* de sufixo inédito a cada quadro) **não** pode ser prevenida no 5º byte porque $D_5 \dots D_7$ ainda não foram transmitidos.
   * **Prevenção de reincidência pré-EOF pós-`D7`:** Uma vez confirmada pelo Estágio 2, a assinatura exata de 8 bytes `(CAN_ID, D0..D7)` é inserida em **`Cache2_BLOCK_FULL`** e consultada em $\mathcal{O}(1)$ **logo após `D7`** (dentro da janela nominal de `38 µs` antes do `EOF`), prevenindo pré-EOF todas as repetições exatas daquele quadro malicioso sem bloquear prefixos legítimos. *(Como ablação opcional pós-Marco 1, avalia-se também `iForest_8F` quantizado dentro de $T_{\text{code-budget}}(N=8)$).*

### 1.2 Restrição Crítica da Interface Física de Hardware (`MCP2515` vs. Captura Bit a Bit)
Um quadro CAN 2.0A padrão ($\text{DLC}=8$) possui 108 bits nominais ($216\thinspace\mu\text{s}$ a `500 kbps`, $T_{\text{bit}} = 2\thinspace\mu\text{s}$, sem *bit stuffing*):
* **SOF + ID (11b) + Controle/DLC:** `19 bits` ($38\thinspace\mu\text{s}$).
* **Primeiros 5 bytes ($D_0 \dots D_4$):** `40 bits` ($80\thinspace\mu\text{s}$).
* **Sufixo de dados ($D_5 \dots D_7$):** `24 bits` ($48\thinspace\mu\text{s}$).
* **CRC (15b) + Delim (1b) + ACK (2b) + EOF (7b):** `25 bits` ($50\thinspace\mu\text{s}$).

Descontando os `6 bits` ($12\thinspace\mu\text{s}$) do *Active Error Flag*, há dois orçamentos nominais no fio e seus correspondentes orçamentos reais de software:

$$
T_{\text{code-budget}}(N=5) = 86\thinspace\mu\text{s} - \big(T_{\text{rx-decode}} + T_{\text{io/ipc}} + T_{\text{tx-prop}} + T_{\text{os-jitter}}\big)
$$

$$
T_{\text{code-budget}}(N=8,\enspace \text{pós-}D_7) = 38\thinspace\mu\text{s} - \big(T_{\text{rx-decode}} + T_{\text{io/ipc}} + T_{\text{tx-prop}} + T_{\text{os-jitter}}\big)
$$

> **Bloqueador de Hardware Identificado (`MCP2515` SPI convencional):** O controlador `MCP2515` (citado no artigo-base de 2021) transfere o quadro do *Message Assembly Buffer (MAB)* para `RXB0`/`RXB1` e gera interrupção SPI **somente após o `EOF`**, além de não oferecer comando SPI para injetar 6 bits dominantes arbitrários no meio de um quadro alheio.  
> Assim, uma bancada física real (`v1.1`/`v2.0`) exige **desserialização bit a bit direta do pino `CAN_RX` do transceptor (`MCP2551`/`TJA1050`)** (*bit unstuffing* em tempo real) e **acionamento direto de `CAN_TX` por 6 tempos de bit ($12\thinspace\mu\text{s}$)** via PIO (`RP2040`/`RP2350`, com precedente de infraestrutura de comunicação em `can2040`), MCU dedicado ou CPLD/FPGA — hipótese física de temporização e sincronização de *Error Flag* que permanece sujeita à validação em bancada/osciloscópio na `v1.1`. Adicionalmente, executar a inferência inteira dos Níveis 0–1 **localmente no mesmo MCU/PIO** elimina o salto $T_{\text{io/ipc}}$ até uma Raspberry Pi 4 no caminho crítico.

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

   $$
   \Delta t_i = t_{\text{atual}} - t_{\text{último válido}}(i), \qquad R_{\Delta t}(i, t) = \max\left(0,\enspace \frac{\mu_{\Delta t, i} - \Delta t_i}{\sigma_{\Delta t, i} + \epsilon_{\Delta t}}\right)
   $$

   *(Note-se que $R_{\Delta t}$ é unilateral — penaliza apenas intervalos anormalmente curtos $\Delta t_i < \mu_{\Delta t, i}$ típicos de *DoS*/*Replay* acelerado; lacunas maiores $\Delta t_i > \mu_{\Delta t, i}$ não geram penalidade em $R_{\Delta t}$, sendo compensadas de forma limitada em `L1`/`L2` via $g_{\text{eff}}$ derivado do tempo real decorrido, conforme Seção 2.3).*

---

## 2. Semântica Física dos Modos A/B, Caches Seguras ao Sufixo e Ordenação Assíncrona

### 2.1 Semântica Física CAN 2.0A da Política de Três Zonas (Modo A vs. Modo B)
Em um barramento CAN 2.0A real, **injetar um *Active Error Flag* após `D4` interrompe imediatamente a transmissão do quadro no fio — os bytes `D5..D7` nunca chegam a ser transmitidos naquela tentativa**. Portanto, não é fisicamente possível abortar um quadro inédito em `D4` e, ao mesmo tempo, alimentar o Estágio 2 com os 8 bytes completos daquele mesmo quadro.

Por isso, a `v2.0` define dois regimes operacionais **fisicamente realizáveis e distintos**:
* **Zona `HARD_ANOMALY` ($s_1 < \tau_{\text{hard}}$) e `Modo A` (*Hard-Block* Estrito, Tolerância Zero):**
  * Injeta *Active Error Flag* imediatamente após `D4` (`FFE = 0`), **sem depender de confirmação de 8 bytes pelo Estágio 2** (pois `D5..D7` foram abortados no fio).
  * Reservado a anomalias severas (`HARD_ANOMALY`) ou a IDs críticos de atuação/comando que exigem exposição zero; exige calibração ultra-conservadora de $\tau_{\text{hard}}$ para manter o risco de `Bus-Off` próximo de zero.
  * *(Nota de simulação: no simulador offline da `v1.0`, o acesso aos 8 bytes após bloqueio em `D4` constituía uma idealização de oráculo; na `v2.0`, o simulador aplica estritamente a semântica física do fio, ocultando `D5..D7` do Estágio 2 sempre que o quadro for abortado em `D4`!)*
* **Invariante Anti-*State-Freeze Latch-Up* (Detectores *Stateful* vs. `Modo A`):**
  * Como o estado temporal (`last_payload`, `ema_q8`, janelas `AR`) **não** é atualizado em quadros bloqueados (regra anti-*history poisoning*), permitir que um detector de payload *stateful* (`R_L1`, ou `R_L2` no Marco 2) acione `HARD_BLOCK` (`Modo A`) diretamente sem auditoria do Estágio 2 provoca um modo de falha de travamento permanente (**_State-Freeze Latch-Up_**): após uma única mudança legítima de regime operacional (ex.: ativação de atuador/troca de estado no ID `0x4C1` do `OpelAstra`), o estado permanece congelado no regime antigo e bloqueia `100%` dos quadros futuros daquela ECU em *loop* (`BLOCK_D4` → `Bus-Off` → recuperação → `BLOCK_D4`).
  * **Regra arquitetural obrigatória:** Detectores de payload *stateful* (`R_L1`, `R_L2`) **nunca** disparam `HARD_BLOCK` (`Modo A`) sem validação do Estágio 2 — seus alertas são roteados exclusivamente para **`SOFT_SUSPECT` (`Modo B`)**, permitindo que o Estágio 2 aprove transições legítimas (descongelando o estado temporal) e bloqueie rajadas maliciosas via `Cache2_BLOCK_PREFIX`. O bloqueio imediato `HARD_BLOCK` fica restrito a detectores **imunes a travamento de estado**: `R_dt` (onde o relógio físico `ts_ns` sempre avança), `iForest_5F` estático (`L0_HARD`) e *whitelist* de ID no Modo Provisionado. *(Validado empiricamente no Marco 1 pós-auditoria: em `OpelAstra_benign_only`, essa invariante reduziu `Disr1st` de `10,322%` para `1,004%`, `PermLoss` de `10,279%` para `0,871%` e os eventos de `Bus-Off` de `3.272` para `147`, uma queda de `22,3×`.)*
* **Zona `SOFT_SUSPECT` ($\tau_{\text{hard}} \le s_1 < \tau_{\text{safe}}$) sob `Modo B` (`Shadow-Verify`):**
  * **Único modo fisicamente compatível com auditoria de 8 bytes pelo Estágio 2 em quadros inéditos:** permite que o **1º quadro isolado** na zona cinzenta conclua a transmissão até o `EOF` (sem gerar `TEC += 8`), capturando `D5..D7` reais do fio para o `Worker_Stage2`.
  * **Transparência no Modelo de Segurança:** O Modo B atua como **detecção no 1º quadro + prevenção pré-EOF a partir do 2º quadro** (via `Cache2_BLOCK_PREFIX` ou `Cache2_BLOCK_FULL`). A avaliação separa obrigatoriamente: (i) *Prevenção Imediata Pré-EOF*, (ii) *Prevenção de Rajada Subsequente* e (iii) *Exposição de Primeiro Quadro (`First-Frame Exposure — FFE`)*.

### 2.2 Particionamento em Três Tabelas de Cache 2 (Prefixo vs. Quadro Completo Pós-`D7`)
Para eliminar tanto o *bypass* irrestrito da `Cache2_ALLOW` quanto a recorrência de ataques exclusivos no sufixo sem bloquear prefixos legítimos, a `Cache 2` divide-se em **três tabelas estáticas de capacidade fixa**:

1. **`Cache2_ALLOW` (Prefixo + Sufixo Vinculado + Quarentena `PENDING_SUFFIX_AUDIT`):**
   * Armazena o prefixo $P = (c_t, D_0 \dots D_4)$ **vinculado** ao sufixo completo validado $S_{\text{aprov}} = (D_5, D_6, D_7)$, além de `expires_ns` e `uses_left`.
   * **Na Fase B1 (após `D4`):** se $P$ acerta `Cache2_ALLOW` (e não está em quarentena) e a guarda $\Delta t_i$ é satisfeita, suprime o bloqueio do Estágio 1 (evitando `TEC += 8` em falsos positivos repetidos de `iForest_5F`) e marca `VERIFY_SUFFIX_AT_D7`.
   * **Na Fase B2 (logo após `D7`, $\mathcal{O}(1)$ dentro dos `38 µs` pré-EOF):** compara $S_{\text{rx}}$ com $S_{\text{aprov}}$. Se $S_{\text{rx}} \ne S_{\text{aprov}}$:
     1. A entrada `Cache2_ALLOW` é **imediatamente revogada**;
     2. O prefixo $P$ entra em estado de **quarentena `PENDING_SUFFIX_AUDIT`** na `Cache 1` (TTL curto limitado até o veredito do Estágio 2), garantindo que **qualquer quadro subsequente com prefixo $P$ durante a validação pendente seja mantido sob observação e auditado pós-`D7` no Estágio 2** (nunca escapando silenciosamente por `ALLOW` direto no 5º byte);
     3. O quadro completo é despachado com prioridade ao `Worker_Stage2`. **Se a fila $Q_{\max}$ estiver cheia nesse caminho pós-`D7`**, aplica-se a mesma política determinística **Fail-Closed (`BLOCK` pré-EOF na Fase B2)**, incrementando `stage2_queue_drops`.
     *(Na 1ª divergência com fila disponível, não se bloqueia automaticamente antes do veredito do Estágio 2 para não derrubar contadores legítimos de aplicação em `D5..D7` — configurável como bloqueio imediato pós-`D7` em IDs estáticos sem contador).*
2. **`Cache2_BLOCK_PREFIX` (Prefixos Anômalos, consultada na Fase B1 após `D4`):**
   * Indexada por $P = (c_t, D_0 \dots D_4)$ com **comparação exata dos 51 bits** (`11b ID + 40b prefixo`). **Só admite inserção quando o próprio prefixo $P$ violou o Estágio 1 E o quadro completo foi confirmado como anomalia de alta confiança pelo Estágio 2 ($s_2 < \tau_{\text{block-cache}}$)**, com TTL curto limitado e cota `uses_left`.
   * Bloqueia pré-EOF já no 5º byte (`86 µs` nominais) qualquer repetição de rajada do prefixo malicioso.
3. **`Cache2_BLOCK_FULL` (Assinaturas Exatas de 75 Bits, consultada na Fase B2 após `D7`):**
   * Tabela compacta indexada por hash de 64 bits em arranjo `4-Way Set-Associative`, **com comparação obrigatória e exata da chave completa de 75 bits (`11b CAN_ID + 64b D0..D7`) antes de qualquer bloqueio** (o hash atua estritamente como índice de busca, eliminando falsos bloqueios por colisão).
   * **Política anti-envenenamento (Admissão, Margem e TTL curto):** quando um quadro possui prefixo $P$ benigno e o Estágio 2 confirma anomalia restrita ao sufixo $S_{\text{rx}}$, o sistema **não** insere $P$ em `Cache2_BLOCK_PREFIX`. A assinatura de 75 bits só é admitida em `Cache2_BLOCK_FULL` se o escore do Estágio 2 ultrapassar a **margem de alta confiança** ($s_2 < \tau_{\text{block-cache}}$, com histerese opcional `k_confirm >= 1` avaliada experimentalmente) e recebe **TTL curto assimétrico** (ex.: `10–50 ms`) + `uses_left` limitado, garantindo autorrecuperação rápida caso ocorra falso positivo residual do Estágio 2 em um sinal periódico.
   * **Atuação pré-EOF na Fase B2 (após `D7`):** uma consulta $\mathcal{O}(1)$ (~`100–200 ns` em C) identifica qualquer reincidência exata de `(P, S_bad)` e aciona o *Active Error Flag* **antes do `EOF`**, sem jamais bloquear quadros legítimos `(P, S_legit)`.

### 2.3 Ordenação Monotônica, Compensação Temporal Limitada e Fila *Fail-Closed*
Para manter determinismo quando quadros chegam mais rápido que a conclusão do `Worker_Stage2`:
1. **Número de Sequência Global Monotônico (`uint64_t frame_seq`):** Atribuído na chegada de cada quadro (`1, 2, 3, ...`).
2. **Regra de *Commit* Monotônico (`seq > last_committed_seq`) e Política Explícita para Quadros Tardios:**
   * Se o Estágio 2 aprovar tardiamente `seq_1` após um quadro mais recente `seq_2 > seq_1` já ter atualizado o estado temporal daquele ID, o veredito tardio **atualiza apenas `Cache2_ALLOW`**, sendo **intencionalmente descartado para mutação de estado temporal** (evitando retrocesso de `last_valid_ns`, `EMA` ou janelas `AR` sem exigir buffers complexos de *rollback*/*replay*).
   * Toda ocorrência desse descarte é contabilizada em `late_s2_state_skips`.
3. **Separação entre `pending_s2_count` (Telemetria) e `g_eff` (Distância Temporal Real Limitada):**
   * O contador `pending_s2_count` registra apenas quantas tarefas do ID $i$ estão em voo no Estágio 2 (telemetria e pressão de fila) e **nunca** é usado diretamente como multiplicador de tolerância — pois (i) um quadro posterior liberado diretamente pode já ter avançado `last_valid_ns`, e (ii) um atacante não deve poder inflar a tolerância do detector gerando pendências na fila.
   * Em `L1`/`L2`, o fator de passo efetivo $g_{\text{eff}}$ é calculado **exclusivamente a partir do intervalo temporal real desde o último estado confirmado**, com teto rígido $g_{\max}$ (ex.: $g_{\max} = 2$):

     $$
     g_{\text{eff}} = \begin{cases} 1, & \text{se } \Delta t_i \le 1{,}5\thinspace\mu_{\Delta t, i} \cr \min\Big(g_{\max},\enspace \operatorname{round}(\Delta t_i / \mu_{\Delta t, i})\Big), & \text{se } \Delta t_i > 1{,}5\thinspace\mu_{\Delta t, i} \end{cases}
     $$

   * Assim, injeções em rajada ($\Delta t_i \le \mu_{\Delta t, i}$) sempre têm $g_{\text{eff}} = 1$, e mesmo omissões genuínas nunca relaxam a escala além de $\sqrt{g_{\max}}$.
4. **Fila Limitada do Estágio 2 com *Fail-Closed* Uniforme (Fases B1 e B2):**
   * A fila de entrada do `Worker_Stage2` possui capacidade estática fixa $Q_{\max}$ (ex.: `64` ou `128` *slots*, deduplicados pela `Cache 1`).
   * Sob fila cheia (`queue_count == Q_max`), o Coordenador **nunca bloqueia nem degrada para `ALLOW`**: tanto novos `SOFT_SUSPECT` na Fase B1 quanto divergências de sufixo na Fase B2 revertem deterministicamente para **`BLOCK` pré-EOF (*Fail-Closed*)**, registrando `stage2_queue_drops`.

---

## 3. Calibração Empírica Cronológica de Risco e Formulação Operacional do ACI

Em séries temporais automotivas, autocorrelação e mudanças de regime operacional (marcha lenta, aceleração urbana, rodovia) **violam a hipótese de permutabilidade (*exchangeability*)** do *Split Conformal* clássico. Portanto:

1. **Definição Explícita do Risco Alvo e Medição Ponta a Ponta:**
   * O objetivo primário é a **taxa de disrupção benigna por quadro legítimo** ($\text{FPR}_{\text{e2e}} = \mathbb{P}(\text{bloqueio efetivo} \mid \text{quadro benigno})$), monitorada **globalmente** e no **pior `CAN ID`** — distinta da *False Discovery Rate* ($\text{FDR} = \mathbb{P}(\text{quadro benigno} \mid \text{alerta})$).
   * Como a taxa final de bloqueios depende não apenas dos limiares do detector, mas também de `Cache2_ALLOW`, `Cache2_BLOCK_*`, Modos A/B e saturação da fila $Q_{\max}$, os limiares calibrados são **sempre validados pela taxa ponta a ponta da arquitetura completa** no bloco de calibração e no bloco de teste.
2. **Calibração Estática Cronológica (Padrão Obrigatório do Marco 1):**
   * No bloco cronológico reservado $\mathcal{D}_{\text{cal}}$, extraem-se os quantis empíricos de não-conformidade para $m$ escores ($S_{\text{static}}, S_{\text{temp}}, R_{\Delta t}$) com correção conservadora de Bonferroni ($\alpha_{\text{hard}}/m$ e $\alpha_{\text{soft}}/m$). Trata-se de **calibração empírica cronológica**, sem reivindicar garantia teórica *distribution-free* sob mudança de regime.
3. **Extensão Experimental Futura (Fora do Marco 1) — Controlador Adaptativo de Discordância S1/S2 (Inspirado em ACI):**
   * O ACI clássico (Gibbs & Candès) exige feedback verdadeiro de erro em cada passo; no nosso sistema em operação, quadros bloqueados em `Modo A` não chegam ao Estágio 2 e quadros liberados diretamente pelo Estágio 1 podem conter falsos negativos. Logo, qualquer feedback online baseado no Estágio 2 mede a **discordância verificável entre S1 e S2**, e **não** controla diretamente o $\text{FPR}_{\text{e2e}}$ real.
   * Por essa razão, **ACI fica explicitamente adiado para fora dos Marcos 1 e 2**. Caso seja investigado futuramente como experimento isolado sob mudança de regime, ele ajustará **apenas a fronteira $\tau_{\text{safe}}$** (mantendo $\tau_{\text{hard}}$ fixo e ultra-conservador), sendo avaliado estritamente como controlador experimental de discordância S1/S2 e nunca apresentado como garantia de controle de $\text{FPR}_{\text{e2e}}$.

---

## 4. Especificação Revisada da Escada de Ablação (Níveis 0 → 3)

### Nível 0 — `iForest_5F` Quantizado em Inteiros (*Aproximação Controlada*)
* **Comparações de atributo exatas em `uint8_t`:** Para $x_b \in \lbrace 0,\dots,255 \rbrace$, $x_b / 255 \le p \iff x_b \le \lfloor 255 \cdot p \rfloor$ preserva exatamente o caminho de decisão nas árvores.
* **Quantização de profundidade das folhas (aproximação):** Como a profundidade efetiva soma o nível da folha ao termo harmônico fracionário $c(n_{\text{leaf}})$, quantizar $d_\ell^{\text{q}} = \text{round}(256 \cdot d_\ell)$ em `uint16_t` (Q8.8) e eliminar `exp2()` por monotonicidade ($R_{\text{static}} = -\sum_t d_{\ell(t)}^{\text{q}}$) é uma **aproximação numérica controlada**.
* **Verificação em Duas Partes:** Comprovar separadamente (1) paridade exata de caminho de ramos em `uint8_t`; e (2) erro máximo de quantização e taxa de inversão decisória (*flip rate*) frente a `float64`, incluindo amostras próximas à fronteira ($|\text{score} - \text{offset}| \to 0$).

### Nível 1 — Estatísticas Incrementais Multi-Escala por `CAN ID` ($\mathcal{O}(1)$)
Para cada `CAN ID` conhecido (`slot` $\in [0, M_{\text{ids}}-1]$) e byte $b \in \lbrace 0..4 \rbrace$:

$$
\mu_{i,t}^{(b)} = (1 - \lambda)\thinspace\mu_{i,t-1}^{(b)} + \lambda\thinspace x_{i,t}^{(b)}, \qquad \lambda \in \left\lbrace \frac{1}{16}, \frac{1}{32} \right\rbrace
$$

$$
R_{\text{L1}}(i, t) = \max_{b \in \lbrace 0..4 \rbrace} \left(\frac{|x_{t,b} - x_{i,t-1}^{(b)}|}{\sqrt{g_{\text{eff}}}\thinspace\sigma_{\Delta, i, b} + \epsilon}\right) + \beta \cdot \frac{1}{5}\sum_{b=0}^{4} \frac{|x_{t,b} - \mu_{i,t-1}^{(b)}|}{\sigma_{\text{ema}, i, b} + \epsilon}, \qquad \epsilon = 0{,}5
$$

onde $g_{\text{eff}} \in [1, g_{\max}]$ é derivado exclusivamente do intervalo real $\Delta t_i / \mu_{\Delta t, i}$ (Seção 2.3).
* **Pegada de memória:** `~64 B`/ID $\times 85 \approx 5{,}4\text{ KiB}$ (cópia única) → **`~21,7 KiB` totais** (`1` estado autoritativo privado do escritor + `3` buffers do *SPSC Triple Buffering*, abaixo da capacidade típica de 32 KiB da L1D — residência real em cache a confirmar empiricamente).
* **Ressalva Científica (Multimodalidade e Invariante Anti-*Latch-Up*):** Sinais CAN exibem múltiplos regimes normais; uma única EMA e $\sigma$ por ID sofrem picos em manobras/mudanças de estado legítimas. Pela **Invariante Anti-*State-Freeze Latch-Up*** (Seção 2.1), alertas de $R_{\text{L1}}$ **nunca** disparam `HARD_BLOCK` (`Modo A`) diretamente, sendo sempre mediados por `SOFT_SUSPECT` + Estágio 2 (enquanto $R_{\Delta t}$, imune a congelamento porque o tempo avança, preserva `HARD_BLOCK`). Essa limitação multimodal motiva a comparação experimental contra o Nível 2 (`AR(k=4)` / `Micro-MLP`) no Marco 2.

### Nível 2 — Preditor Causal Pré-Computado entre Frames (`AR(k=4)` / `Micro-MLP`)
* **Variante 2a — `AR(k=4)` Linear por `CAN ID` (*Ridge Regression* com $\lambda$ por Byte de Saída):**

  $$
  \hat{x}_{i,t}^{(5)} = \mathbf{b}_i + \sum_{m=1}^{4} \mathbf{W}_{i,m}\thinspace z_{i,t-m}^{(8)} + \mathbf{w}_{\Delta t, i}\thinspace\log(1 + \Delta t_{i,t-1})
  $$

  * `170` parâmetros por ID (`5 × (4×8 + 1 + 1)` = `165` pesos + `5` vieses): para `85` IDs, consome **`~57,8 KiB` em `float32`** (ou **`~28,9 KiB` em `int16`** — `16,7 KiB` para os `46` IDs ativos do `OpelAstra`), com **paridade decisória exata entre `float32` e `int16`** em todos os cenários.
* **Variante 2b — `Micro-MLP` Causal Residual (`33 -> 16 (ReLU) -> 5`):**
  * *Por ID:* `629` parâmetros $\times 85$ IDs $\approx$ **`213,9 KiB` em `float32`** (**`~107 KiB` em `int16`**, residente em **L2**).
  * *Compartilhada com Embedding de ID (`[Emb_8(c_i) || z_33] = 41 -> 24 (ReLU) -> 5`):* **`8,4 KiB` (`8.628 B`) totais** (fixos para até 128 IDs, residente em L1).
* **Descobertas Arquiteturais do Marco 2 (100% Aprendidas no Bloco 1 → Bloco 2, Zero Vazamento):**
  1. ***Multiplexer Phase-Desync Latch-Up* e Classificação de Regime por Byte (`active_mask` / `wrap_mask`):** Em IDs multiplexados reais de período 4 (ex.: `0x1C4`, `0x1C8` no `OpelAstra`, com `d0[t] == d0[t-4]` em 100% do traço), um único aborte ou omissão desloca o anel de 4 frames em 1 slot de fase e faz qualquer preditor lag-4 divergir permanentemente. No Bloco 1, cada byte $b \in \lbrace 0..7 \rbrace$ é classificado em:
     * `active_mask` bit $= 1$: `CONST` ($\text{span} = 0$), `SMOOTH` ($\text{p95}(|\Delta_{\text{circ}}|) \le 16$ sem saltos $>128$) e `WRAP` ($\text{p95}(|\Delta_{\text{circ}}|) \le 16$, $\max|\Delta_{\text{raw}}| > 128$, $\max|\Delta_{\text{circ}}| \le 32$, contadores/encoders módulo-256 como `0x0C5 D1/D5` e `0x320 D2`);
     * `active_mask` bit $= 0$ (excluídos de $R_{\text{L2}}$/$R_{\text{AR8}}$): `MUX` ($\text{eq}_{2,3,4} \ge 0{,}85 \land \text{eq}_1 < 0{,}25$), `SWITCH` (chaves discretas com salto $>128$ e $|\Delta_{\text{circ}}| > 32$, ex.: `0x0F9 D1`) e `NOISY` (CRCs/LSBs com $\text{p95}(|\Delta_{\text{circ}}|) > 16$).
     * Ambos os bitmasks ocupam 2 bytes de *padding* já existentes em `L2IdCalParams` (**0 bytes extras de RAM**). Para não criar pontos cegos nos bytes de prefixo excluídos ($\neg\text{active-mask} \cap \lbrace 0..4 \rbrace$, ex.: `0x5A0 D2` no `Speedometer`), a Fase B1 aplica um **Guarda de Domínio por ID Invariante a Fase** (`[lo_b, hi_b]` de Bloco 1+2) que roteia violações exclusivamente para `SOFT_SUSPECT`.
  2. ***Unwrapping* Circular ($\mathbb{Z}/256\mathbb{Z}$), Escala Robusta e Regularização Independente por Saída:** Em bytes `WRAP`, as janelas de entrada e o alvo são localmente desenrolados em relação a $x_{t-1,b}$ ($z_{k,b} = 0{,}5 + \text{wrap-diff}(x_{t-k,b}, x_{t-1,b})/256 \in [0, 1]$), e o resíduo na Fase B1/Estágio 2 usa distância circular $e_b = \min(|x_{t,b} - \hat{x}_{t,b}|,\thinspace 256 - |x_{t,b} - \hat{x}_{t,b}|)$. A escala de resíduo substitui `std` (inflado $46\times$ por *wraps* `254 -> 0`) por $\sigma_{\text{res}, b} = \max(1{,}4826\cdot\text{MAD}_b,\enspace 0{,}5\cdot Q_{0.95, b},\enspace 0{,}5)$. A seleção de $\lambda$ Ridge **por byte de saída** (e perda ponderada por `active_mask` nas MLPs) impede que bytes ruidosos/CRC dominem a regularização de bytes físicos suaves (em `0x0C5 D1`, $\sigma_{\text{res}}$ caiu de `23,30` para `0,50`, com `RMSE = 0,41` byte).
  3. **Calibração Conjunta Bloco 1/2, `Stage2TemporalHybrid` (`AR8`), Histerese `k=2`, Ordenação Monotônica Estrita em C11/L2/`AR8` e Re-ancoragem Preservando Velocidade:** Os limiares $\tau_{\text{L2,soft}}$ ($\alpha = 0{,}005$) e $\tau_{\text{AR8}}$ ($\alpha = 0{,}001$) tomam $\max(Q_{\text{B1-val}}, Q_{\text{B2-cal}})$, impedindo subcalibração quando um ID fica estacionário no Bloco 2. O Estágio 2 combina `iForest_8B` + envelope estático + `AR8(k=4)` sobre `active_mask`, com histerese `k_confirm = 2`. Anomalias puramente de trajetória (`S2_AR8_TRAJ` em payloads estaticamente válidos) **nunca** populam `Cache2_BLOCK_PREFIX` nem `Cache2_BLOCK_FULL` — armam apenas o guarda temporário por ID (`TTL = 30 ms`, exclusivo para suspeitas vindas da Fase B1 e nunca de `SRC_SHADOW_ADMIT`, com `s2_score <= -0,20`) para interceptar rampas de prefixo variável. O *commit* de estado temporal em `SRC_SHADOW_ADMIT` é **adiado até a confirmação `is_anom == 0` do Estágio 2**, e a regra de ordenação monotônica (`seq > last_committed_seq`) é aplicada **uniformemente** no estado C11, no preditor L2 **e** no histórico interno do `AR8` (`_live_last_seq`, defesa em profundidade contra retrocesso por aprovações tardias). Após lacunas longas ($\Delta t > \max(250\text{ ms}, 15\thinspace\mu_{\Delta t})$ para 2 quadros com passo $\le$ `p99` do Bloco 1, ou $\Delta t > \max(400\text{ ms}, 30\thinspace\mu_{\Delta t})$ para 3 quadros com aceleração circular $|\Delta^2 x|$ limitada em velocidades de rodovia), o histórico é re-ancorado preservando a velocidade observada (`S2_REANCHOR_ALLOW`), mantendo numeração sequencial monotônica exata sem saltos duplos.
* **Escore no 5º byte:** $R_{\text{L2}}(i, t) = \max_{b \in \lbrace 0..4 \rbrace,\thinspace b \in \text{active-mask}} e_b(x_{t,b}, \hat{x}_{i,t,b}) / (\sqrt{g_{\text{eff}}}\thinspace\sigma_{\text{res}, i, b} + \epsilon)$, usando $\hat{x}_{i,t}^{(5)}$ pré-computado pós-`ALLOW` (medido individualmente em C por arquitetura: `P99 = 54–61 ns` na Fase B1 para todas as 4 variantes; `P99 = 314 ns` na Fase C para `AR4_i16`).
* **Veredito Empírico do Marco 2 (Auditoria Final Fechada, Latências Reais Medidas em C em Todos os Caminhos D4/D7 e 10 Cenários Cronológicos):** **`AR4_i16` (`k_confirm = 2`)** venceu claramente a comparação contra `MLP_PerID` e `MLP_Shared` com paridade exata frente a `AR4_f32`:
  * **Memória C auditada (`OpelAstra`, `python_runtime_excluded = true`):** **`403,1 KiB`** no caminho crítico em tempo real (`rt_path_c_bytes`: `L0 = 231,4 KiB` + `L1 = 14,3 KiB` + `Caches C11 = 101,4 KiB` + `L2 = 56,1 KiB` alocados p/ 128 slots, dos quais `16,7 KiB` são pesos ativos) + **`2.093,2 KiB`** no Estágio 2 assíncrono (`stage2_async_c_bytes`: `iForest_8B` global/por-ID + `AR8`), totalizando **`2.496,4 KiB` (`2,44 MiB`)** em C (`701,6 KiB` no `Speedometer`; `1.523,7 KiB` no `Fuzzing`).
  * **Latência e prazos reais medidos em C (`D4` e `D7`):** **`D4Miss = 0` e `D7Miss = 0`** em todos os 25 runs do Passo 1d e nos 69 runs do Passo 2d sob amostragem real em C (`L0 P50 = 2,82–5,35 µs`, `P99 = 5,79–15,05 µs`, `Max = 13,1–32,1 µs`; `L1 P99 = 119–154 ns`; `Cache B1 P99 = 155–211 ns`; **lookup C isolado `Cache D7 BLOCK_FULL 75-bit` (`ips_c11_lookup_block_full()`): `P50 = 54–78 ns`, `P99 = 77–108 ns`, `Max = 4,4–11,8 µs`**; `L2_B1` por arquitetura `P99 = 54–61 ns`). *(Nota de escopo: na Fase B2, a medição em C cobre o lookup isolado `BLOCK_FULL 75-bit`; a temporização completa do ramo de divergência de sufixo e garantias de WCET sob hit/miss/contenção em hardware pertencem ao daemon integral em 3 threads C da trilha `v1.1`.)*
  * **Prevenção e disponibilidade ponta a ponta:** zero regressão em ataques reais (`Replay 96,7%`, `DoS 99,5%`, `Speedometer 96,6%`, `Fuzzing 82,5%`), corte pela metade na disrupção benigna (`Disr1st`/`PermLoss`) e pior ID em relação ao Marco 1 (`Replay`: `Disr1st 1,893%` → **`0,980%`**, `PermLoss 1,623%` → **`0,801%`**, `WorstID 21,38%` → **`5,95%`**, `BenBO 766` → **`391`**; `DoS`: `Disr1st 2,590%` → **`1,274%`**, `PermLoss 2,295%` → **`1,040%`**, `WorstID 31,30%` → **`7,80%`**, `BenBO 683` → **`323`**; `Fuzzing`: `Disr1st 0,264%` → **`0,190%`**, `BenBO 42` → **`31`**; `OA_benign`: `Disr1st 1,006%`, `PermLoss 0,873%`, `WorstID 10,39%` → **`9,42%`**, `D7Blk = 0`; `MultiECU8 OA_benign`: `Disr1st 2,794%` → **`2,324%`**), **`84,2%`** em `OpelAstra_suffix_rec75` (`D7Blk = 0`) vs **`0,0%`** honesto em `OpelAstra_suffix_live` (limite informacional de `N=5`), e salto nos ataques furtivos *in-cadence/in-range* (estritamente 1 byte `D1` em `0x0C5`) de `0,0%–4,1%` (Marco 1) para **`84,2%` (`Step`)**, **`82,8%` (`Ramp`)** e **`33,3%` global / `83,3%` nos 2 bursts não-estacionários (`Stale Replay`)**. Bloqueios benignos residuais em `D7` permanecem declarados onde ocorrem (`17` em `Replay`, `8` em `DoS`, `90` em `Speedometer`, e `0` em todos os demais 7 cenários).

### Nível 3 — *ID-Triggered Value-Calibrated Cross-ID Micro-Attention* (Concluído & Auditado sob Split 4-Vias + BH-FDR)
Especificação detalhada em `docs/marco3_spec.md`, implementação ISO C11 em `v2/csrc/level3_cross_id.{h,c}` e política em `v2/level3_policy.py`:
1. **Tabela `PerIdKVCache` sem *Eviction* (`M_max = 128` slots) e Particionamento em 4 Vias do Bloco 1 (Zero Reutilização):**
   * Cada ID possui um *SPSC Triple Buffer* individual (`PerIdKvTripleBuf[128]`, sem *eviction* para IDs conhecidos) armazenando `x_norm[8]`, `frame_seq` e `ts_ns`, acompanhado de máscara atômica de isolamento de culpa (`suspect_masked[128]`, escritor único Thread 2) e micro-janela local na Thread 1 (`t1_local_suspect_until_ns[128]`).
   * O Bloco 1 é particionado em **4 fatias cronológicas disjuntas**: `B1_fit (55%)` (pesos e grafo inicial) → `B1_es (15%)` (*early stopping*, $\lambda$ Ridge e re-poda Pass 1 → Pass 2) → **`B1_gate (20%)` (tocada estritamente uma única vez sobre o modelo congelado para $R^2 \ge 0{,}70$, permutação circular em blocos $B = 2.000$ com deslocamento mínimo efetivo auditado $\ge 5{,}0\text{ s}$ e controle global Benjamini-Hochberg FDR $q = 0{,}01$)** → `B1_cal (10%)` + `Bloco 2` (escala $\sigma_{\text{L3}}$, limiares $\tau$ e estacionariedade; zero contato com Bloco 3).
2. **Causalidade Explícita, Expiração por Idade Máxima ($T_{\max}$), Suporte Mínimo de Parceiros e Escritor Único T2:**
   * Na Fase A (`ID+DLC -> D4`, orçamento `60 µs`), cada parceiro $p$ só participa se satisfizer simultaneamente:

     $$
     \text{active}(p) = 1 \enspace\land\enspace \text{slot}_p.\text{frame-seq} < \text{seq}_t \enspace\land\enspace 0 \le \Delta \tau_{t,p} \le T_{\max}(p) \enspace\land\enspace \neg\text{suspect}(p)
     $$

     com $T_{\max}(p) = \text{clip}(5\thinspace\mu_{\Delta t, p},\thinspace 100\text{ ms},\thinspace 1000\text{ ms})$. Quando `valid_count == 0`, retorna `L3_available = 0` sem `NaN` nem FP espúrio.
   * **Atenção calibrada em valor ($H = 2, d_k = 8$):** cada parceiro $p$ projeta sua chave compartilhada $k_p^{(h)}$ e sua predição calibrada de valor $\mathbf{v}_{i,p} = \mathbf{W}_{V,i,p}\tilde{\mathbf{x}}_p + \mathbf{b}_{V,i,p} \in \mathbb{R}^5$, ponderada por `softmax` com viés estrutural $a_{i,p}^{(h)}$ e decaimento contínuo de idade $-\gamma_{i,h}\log(1 + \Delta\tau_{t,p}/\tau_0)$ ($\gamma_{i,h} = \text{softplus}(\tilde{\gamma}) > 0$) e fusão por *gate* aprendido por byte $g_{i,b} \in (0, 1)$.
   * **Guarda de Suporte Mínimo de Parceiros (`valid_partners_count >= 2`, *Anti-Empate 1-vs-1*) e Escritor Único T2:** tanto `SRC_R_L3` (`uint16_t src_mask`, bit `1 << 8`) quanto a confirmação assíncrona ortogonal `S2_L3_CROSSID` (avaliada estritamente sobre o **`L3CausalSnapshot` imutável**, contrato `T8`) exigem $\ge 2$ parceiros válidos simultaneamente frescos — evitando inversão de culpa em empates `1-vs-1` *(requisito mínimo de disponibilidade de contexto, não tolerância bizantina formal entre ECUs independentes)*. `S2_L3_CROSSID` **nunca** popula `Cache2_BLOCK_PREFIX` nem `Cache2_BLOCK_FULL` (`T5`); arma apenas o guarda temporário por ID (`_id_l3_guard_until_ns`, escritor único estrito da Thread 2 atualizado via fila de eventos T1→T2 `REFRESH`/`HEAL`) com `TTL_L3_guard = clip(2.5 * mu_dt, 100 ms, 650 ms)` e autorrecuperação imediata no 1º quadro benigno coerente.
3. **Veredito Empírico Final do Marco 3 (`v2/results/step3d_marco3_eval.json`, 4 Datasets, `110` Execuções Pareadas):**
   * **Tempo real & memória C (`python_runtime_excluded = true`):** **`PhaseAMiss = 0`, `D4Miss = 0`, `D7Miss = 0`** em todas as `110` execuções; `L3_ATTN Phase A P50 = 328 ns` (`OA`) / `1,83 µs` (`RC`), **`P99 = 367 ns` (`OA`) / `2,15 µs` (`RC`)** (`28×–163×` abaixo de `60 µs`), `Max = 2,34–13,5 µs`; `Phase B1 P99 = 54–67 ns`; `Phase C P99 = 111–112 ns`; RAM C L3 = **`72,2 KiB` (`73.960 B`, dos quais `9.984 B` são pesos ativos)**, mantendo `rt_path_c_bytes` total (`L0+L1+Caches+L2+L3`) em **`478,2 KiB` (`OpelAstra`)** / **`471,2 KiB` (`RenaultClio`)** (`< 500 KiB`).
   * **Disponibilidade e não-regressão (`11/11` controles verificados programaticamente no Gate):** `OpelAstra_benign_only` `Disr1st = 2,253% -> 2,335%` (**`+0,0826 p.p. <= +0,15 p.p.`**); `RenaultClio_benign_only` `8,529% -> 8,529%` (**`+0,0000 p.p.`**); `Speedometer` e `CarHacking_Fuzzing` com **`cal_IDs = 0`** e `0,000%` de regressão; **`non_regression_controls_ok = True`** com **`0,000 p.p.`** de regressão nos 11 controles dos Marcos 1 e 2.
   * **Ganho pareado nos 13 cenários cegos ao Marco 2 (Passo 3a) e Enquadramento Honesto do *Gate*:**
     * **`RenaultClio` (`6` cenários, piso Marco 2 = `0,2%`, `n = 35` eps, `S = 6`):** **`L3_ATTN = 56,5%`** médio (`ΔPrev_ep = +60,34 p.p.`, **IC 95% episódio `[+49,78; +70,06]`**, **IC 95% hierárquico `[+28,32; +80,88]`**; `90,3%–100,0%` em `|diff|>=3` nos 5 cenários com suporte ≥ 2; `0,0%` em `silence_atk 0x354` sob empate `1-vs-1`; separado `creplay 0x29A`: `33,4% -> 98,0%`).
     * **`OpelAstra` (`7` cenários, piso Marco 2 = `1,6%`, `n = 68` eps, `S = 7`):** **`L3_ATTN = 38,1%`** médio (`ΔPrev_ep = +35,95 p.p.`, **IC 95% episódio `[+27,84; +44,66]`**, **IC 95% hierárquico `[+14,18; +61,21]`** — estritamente positivo mesmo sob agrupamento hierárquico!). Nos **4 cenários de `0x0C9:D4`** (`4` parceiros frescos), `L3_ATTN` atinge **`66,6%` médio (`+63,9 p.p.`, `38/38` episódios detectados, `86,9%–96,7%` em `|diff|>=3` em *Freeze*, *Contradictory-Replay* e *Partner-Silence+Attack*)**; já nos **3 cenários de `0x3F9:D3`**, o 2º parceiro descoberto no split 4-vias (`0x4C1`) frequentemente expira frente a `0x3F9`, levando `min_valid_partners = 2` a suprimir conservadoramente `89/104` quadros (`0,0%` sem falsos bloqueios).
     * **Superioridade comprovada sobre ablações e veredito honesto:** `L3_ATTN` supera amplamente `L3_ATTN_FIFO16` (`+35,95` vs. `+1,05 p.p.` no `OA` = **`34×`**; `+60,34` vs. `+14,48 p.p.` no `RC` = **`4,2×`**) e oferece compromisso muito superior ao `L3_LINEAR` em disponibilidade (`OA Disr1st +0,0826 p.p.` vs. **`+11,0286 p.p.`**, `BenBO 589` vs. **`3.875`**). Sob o protocolo rigoroso 4-vias sem *split-shopping*, `passes_strict_gate = False` (pelo limiar fixo ≥ +50 p.p. simultâneo nos dois veículos: `+60,34` no `RC`, `+35,95` no `OA`), qualificando **`L3_ATTN`** com rigor científico como **módulo Cross-ID opcional validado com ganho estatisticamente positivo nos dois veículos e alta eficácia (`+60` a `+64 p.p.`) em clusters com ≥ 2 parceiros frescos simultâneos**.

---

## 5. Sincronização Concorrente Livre de *Data Race* em ISO C11 (Invariante de Escritor Único)

No modelo de memória **ISO C11 (`ISO/IEC 9899:2011 §5.1.2.4`)**, um *Seqlock* ingênuo que lê campos não atômicos (`float`, `uint64_t`) concorrentemente com um escritor constitui formalmente uma *data race* (**Comportamento Indefinido — UB**), mesmo que o leitor descarte o resultado ao detectar alteração em `seq_ver` (Boehm, 2012).

### 5.1 Invariante Arquitetural de Escritor Único (Topologia em 3 *Threads* SPSC)
Para garantir formalmente a hipótese **SPSC (1 Produtor / 1 Consumidor)** tanto nos *Triple Buffers* quanto nos *Seqlocks* atômicos da `Cache 2` — sem jamais permitir escrita simultânea de duas *threads* sobre o mesmo estado:
* **`Thread 1` (Caminho Crítico em Tempo Real — Somente Leitura):** executa as Fases A, B1 e B2 lendo exclusivamente `CanIdTripleBuf`, `PerIdKvTripleSlot` e `Cache2_*`. Nunca muta estado compartilhado; ao concluir o quadro, publica eventos (`DIRECT_ALLOW`, `SOFT_SUSPECT`, `SUFFIX_DIVERGENCE`) em um anel SPSC para a `Thread 2`.
* **`Thread 2` (*State Manager* — Escritor Único Exclusivo):** drena os eventos da `Thread 1` e os vereditos retornados pela `Thread 3`, detém a **cópia autoritativa privada** (`authoritative_state[M_ids]`), aplica a regra `seq > last_committed_seq`, gerencia `pending_s2_count` e a quarentena `PENDING_SUFFIX_AUDIT`, e é a **única *thread* que escreve** em `CanIdTripleBuf`, `PerIdKvTripleSlot` e `Cache2_*`.
* **`Thread 3` (`Worker_Stage2` — Inferência Pura *Stateless*):** consome quadros de 8 bytes da fila limitada $Q_{\max}$ alimentada pela `Thread 2`, executa a inferência pesada (`iForest_9F`) sem tocar caches/estados globais e devolve o veredito `(frame_seq, verdict, s2_score)` via anel SPSC para a `Thread 2`.

### 5.2 *SPSC Triple Buffering* ($\mathcal{O}(1)$ sem Laço de Retentativa, *Lock-Free* em C11)
Cada ID possui `1` cópia autoritativa privada na `Thread 2` (`authoritative_state[slot]`) mais `3` buffers de transporte (`buf[3]`), coordenados por `_Atomic uint8_t ready_idx` com `_Static_assert(ATOMIC_CHAR_LOCK_FREE == 2, ...)`:
* **Distinção rigorosa (`lock-free` vs. `wait-free`):** `ATOMIC_CHAR_LOCK_FREE == 2` garante pelo padrão ISO C11 que as operações atômicas são **sempre *lock-free*** (não *wait-free* em todas as arquiteturas, já que instruções LL/SC em ARMv7/v8.0 podem repetir internamente sob contenção; o progresso *wait-free* estrito só se aplica a plataformas com troca atômica em instrução única como `x86-64 XCHG` ou `ARMv8.1+ LSE SWP`). No plano algorítmico, porém, o leitor executa em **complexidade $\mathcal{O}(1)$ sem laços de retentativa**.
* **Estado incremental preservado pelo produtor:** A `Thread 2` atualiza `authoritative_state[slot]` incrementalmente (`EMA`, `last_payload`, `AR`, `dt_mean`), copia o snapshot completo via `memcpy` para `buf[write_idx]` e publica com `prev = atomic_exchange_explicit(&ready_idx, write_idx | 0x80u, memory_order_acq_rel); write_idx = prev & 0x03u;` — evitando que o buffer antigo devolvido pelo consumidor corrompa o estado incremental.
* **Leitor (`Thread 1`):** se `atomic_load_explicit(&ready_idx, memory_order_relaxed) & 0x80u`, troca com `got = atomic_exchange_explicit(&ready_idx, read_idx, memory_order_acq_rel); read_idx = got & 0x03u;` e lê `buf[read_idx]` com acessos comuns sem *data race*.

### 5.3 *Seqlock* C11 sobre Palavras Atômicas (Boehm, 2012), Contratos de Contenção, Cota Versionada e *Clock*
Para `Cache2_ALLOW`, `Cache2_BLOCK_PREFIX` e `Cache2_BLOCK_FULL` (`256`–`2048` *slots*), onde a `Thread 2` é escritora única, cada *slot* empacota seu conteúdo (incluindo a **chave completa de 75 bits** em `Cache2_BLOCK_FULL`) em `_Atomic uint32_t words[W]` com `_Static_assert(ATOMIC_INT_LOCK_FREE == 2, ...)`, acompanhado de vetores atômicos separados `_Atomic uint8_t ref_bits[]` e `_Atomic uint32_t uses_rem[]` (empacotando **`(gen16 << 16) | uses_left16`**, onde `gen16 = ((v + 2) >> 1) & 0xFFFF`):
* **Escritor (`Thread 2`):** grava `seq_ver` ímpar (`release`), grava cada `words[j]` (`release`), **inicializa `uses_rem = (next_gen16 << 16) | uses_left` (`release`) estritamente dentro da seção crítica de `seq_ver` ímpar**, marca `ref_bits = 1` (`relaxed`) e conclui com `seq_ver = v + 2` (`release`).
* **Leitor (`Thread 1`):** lê `v1 = atomic_load_explicit(&seq_ver, memory_order_acquire)` (se ímpar, até 2 tentativas); copia `words[j]` (`acquire`); relê `v2` (`acquire`). Em *hit* válido, executa CAS em `uses_rem` validando **`(cur >> 16) == expected_gen16`**: se a geração mudou (escrita concorrente/reuso do slot), o CAS **não** consome a cota da entrada nova e retorna imediatamente **`contended = 1`**; se compatível, decrementa `uses_left16` (expirando deterministicamente ao atingir `0`) e marca `ref_bits = 1` (`relaxed`) para segunda chance real no *Clock*. *(Cota física de `gen16`: manteve-se `_Atomic uint32_t` para preservar `ATOMIC_INT_LOCK_FREE == 2` em MCUs 32-bit; a `500 kbps` / `216 µs` por quadro, dar a volta nos 16 bits de geração no mesmo slot exigiria $\ge 65.536$ substituições consecutivas $\ge 14{,}1\text{ s}$ com a `Thread 1` congelada no meio de uma leitura de `~100 ns`.)*
* **Política Explícita sob Contenção (`contended == 1`):** em `Cache2_ALLOW`, contenção é tratada conservadoramente como *miss* (segue para avaliação normal); em **`Cache2_BLOCK_PREFIX`**, **`Cache2_BLOCK_FULL`** e **`Cache1` (Quarentena)**, contenção dispara **`Fail-Closed`** (`BLOCK_D4`/`BLOCK_D7` ou quarentena forçada), eliminando *fail-open* sob escrita concorrente.
* **Paridade de Contratos e *Backpressure* Não Bloqueante em C11 (`ips_caches_c11.{h,c}`, `test_c11_tsan.c`):** reserva atômica de fila $Q_{\max}$ (`ips_c11_try_reserve_stage2_slot` / `ips_c11_release_stage2_slot`), bitmask de origem de suspeita (`IPS_SRC_*` + `ips_c11_may_admit_block_prefix`), contador por prefixo na `Thread 2` (`T2PendingPrefixTable`: `ips_c11_t2_pending_prefix_inc` / `dec_and_clear`), tabela local de quarentena na `Thread 1` com capacidade `IPS_T1_LOCAL_QUAR_CAP = 128`, e **empurrão estritamente $\mathcal{O}(1)$ sem *spin-wait* na `Thread 1`** sobre `ring_t1_to_t2` (em anel cheio: `DIRECT_ALLOW` descarta a notificação assíncrona contabilizando `ring_drops`; `SOFT_SUSPECT`/`SUFFIX_DIVERGENCE` libera a reserva atômica e reverte para `Fail-Closed`), todos validados sob `TSan` e `ASan/UBSan` (`v2/results/tsan_asan_report.json`) com saturação real `max_inflight = 8/8` e `ring_drops = 249` sob ASan.
* **Separação de Escopo (Estresse C11 vs. Simulação de Eventos Discretos):** os testes `test_c11_tsan.c` validam em 3 *threads* POSIX reais (`6/6` PASS sob `TSan` e `ASan/UBSan` em `v2/results/tsan_asan_report.json`) a topologia SPSC não bloqueante, contenção, cota vinculada à geração, *Clock*, reserva atômica de `Q_max` e o `PerIdKvTripleBuf` + `suspect_masked` do Nível 3 (`T1`); já os experimentos de avaliação (`run_step1d_marco1_eval.py`, `run_step2d_marco2_eval.py` e `run_step3d_marco3_eval.py`) executam simulação determinística de eventos discretos em Python (com `heap` no relógio virtual, núcleos C via `ctypes` e suíte completa de 9 baterias Python — incluindo `T2–T11` do Marco 3 — versionada em `v2/results/unit_tests_report.json`), deixando o *daemon* RT integral em 3 *threads* C para a trilha `v1.1`.
* **Origem Explícita de Suspeita (`uint16_t src_mask`), Quarentena por Contador, *Shadow-Admission* sem Contaminação e Roteamento Estrito:** a política rastreia a origem da suspeita via bitmask de 16 bits (`SRC_L0_STATIC`, `SRC_R_DT`, `SRC_R_L1`, `SRC_R_L2`, `SRC_DOMAIN_EXCL`, `SRC_UNSEEN_ID`, `SRC_SUFFIX_DIV`, `SRC_SHADOW_ADMIT`, `SRC_R_L3 = 1 << 8`), proibindo promoção para `Cache2_BLOCK_PREFIX` por suspeita puramente temporal/Cross-ID (`R_dt`/`R_L2`/`R_L3` sem violação estática de prefixo), divergência de sufixo ou *shadow-admission*, e proibindo que `S2_AR8_TRAJ` ou `S2_L3_CROSSID` populem `Cache2_BLOCK_FULL`. A quarentena `PENDING_SUFFIX_AUDIT` só é limpa quando o contador de jobs pendentes para `(cid, p5)` chega a zero. Quadros limpos em *miss* de `Cache2_ALLOW` passam por *Shadow-Admission* assíncrona (*best-effort* quando `queue < Q_max / 2`), **adiando o *commit* de estado temporal e `PerIdKVCache` até a confirmação `is_anom == 0` do Estágio 2** (e exigindo margem estática de alta confiança para admitir em `Cache2_BLOCK_FULL`).

```c
#include <stdatomic.h>
#include <stdint.h>

_Static_assert(ATOMIC_CHAR_LOCK_FREE == 2, "Lock-free C11 atomic uint8_t required");
_Static_assert(ATOMIC_INT_LOCK_FREE  == 2, "Lock-free C11 atomic uint32_t required");

// Estado Temporal por CAN ID (cópia autoritativa na Thread 2 + 3 buffers SPSC)
typedef struct {
    uint64_t last_committed_seq; // rejeita updates assíncronos fora de ordem
    uint64_t last_valid_ns;
    uint32_t dt_mean_ns;
    uint32_t dt_std_ns;
    uint8_t  last_payload[8];
    uint16_t ema_q8[5];
    float    pred_next[5];       // Nível 2 (AR k=4 / MLP)
    uint16_t warmup_count;
    uint16_t pending_s2_count;   // telemetria de tarefas em voo (não multiplica tolerância)
} CanIdTemporalState;

typedef struct {
    CanIdTemporalState buf[3];
    _Atomic uint8_t    ready_idx; // bits [1:0] = índice publicado; bit 7 = NEW_DATA
    uint8_t            write_idx; // exclusivo da Thread 2 (escritor único)
    uint8_t            read_idx;  // exclusivo da Thread 1 (leitor único)
} CanIdTripleBuf;

// Slot da Cache2_BLOCK_FULL compatível com ISO C11 (chave exata de 75 bits: 11b ID + 64b payload)
typedef struct {
    _Atomic uint32_t seq_ver;    // par = estável, ímpar = escrita em curso (escritor único: Thread 2)
    _Atomic uint32_t words[7];   // [0..1]=payload_u64, [2]=(can_id<<16)|uses_left, [3..4]=expires_ns, [5]=flags/ref, [6]=hash_tag
} Cache2FullAtomicSlot;

// Slot individual da Tabela KV-Cache Cross-ID (Nível 3, M_max = 128) via Triple Buffer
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
   * O confinamento de erros ISO 11898 (`TEC += 8`, *Error Passive* $>127$, *Bus-Off* $\ge 256$, recuperação após $128 \times 11$ bits recessivos) pertence fisicamente à **ECU**. Como traços públicos não incluem mapeamento DBC ECU↔IDs, o rastreamento por `CAN ID` é reportado como ***proxy* experimental**, complementado por **análise de sensibilidade com agrupamento sintético de múltiplos IDs por ECU**.
3. **Instrumentação de Tempo, Memória e Métricas Auditáveis:**
   * Latência medida em C com `CLOCK_MONOTONIC_RAW` (nanossegundos) para **todos os estágios e componentes críticos (`L0`, `L1`, `Cache B1`, lookup C isolado `Cache D7 BLOCK_FULL 75-bit` e `L2 Phase B1` medido individualmente por arquitetura)**, reportando `P50`, `P95`, `P99`, `P99.9` e `Máximo` (com temporização completa do ramo de divergência pós-`D7` e WCET sob contenção reservados ao daemon C da trilha `v1.1`), além do *breakdown* explícito de memória C separando `rt_path_c_bytes` vs. `stage2_async_c_bytes` (`python_runtime_excluded = true`).
   * Separação obrigatória de: (i) *Prevenção Imediata Pré-EOF*, (ii) *Prevenção Subsequente pós-1º quadro* (incluindo distinção explícita entre `OpelAstra_suffix_rec75` — assinatura de 75 bits recorrente — e `OpelAstra_suffix_live` — prefixo vivo mutante a cada quadro, limite informacional de $N=5$), (iii) *First-Frame Exposure (`FFE`)*, (iv) **Disrupção Benigna na 1ª Tentativa (`Disr1st` = `first_attempt_benign_disruption_rate`) vs. Perda Permanente Benigna (`PermLoss` = `permanent_benign_loss_rate`)** (global e no pior `CAN ID` vs. $\alpha_{\text{alvo}}$), (v) *Contadores operacionais* (`stage2_queue_drops`, `late_s2_state_skips`, `benign_blocked_d7`) e (vi) *Eventos de Bus-Off (`attacker` vs. `benign` ECU) / Quadros Normais Perdidos*.
