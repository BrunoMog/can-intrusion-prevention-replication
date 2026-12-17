# Visão Geral do Sistema: IPS Ativo Pré-EOF para Barramentos CAN 2.0A

**Autor:** Bruno Antonio dos Santos Bezerra (`basb@cin.ufpe.br`) — Centro de Informática (CIn), Universidade Federal de Pernambuco (UFPE)  
**Repositório:** <https://github.com/BrunoMog/can-intrusion-prevention-replication>  
**Trabalho de referência (*baseline*):** P. F. de Araujo-Filho *et al.*, *"An Efficient Intrusion Prevention System for CAN: Hindering Cyber-Attacks With a Low-Cost Platform"*, **IEEE Access**, vol. 9, pp. 166855–166869, 2021 ([DOI: 10.1109/ACCESS.2021.3136147](https://doi.org/10.1109/ACCESS.2021.3136147)).

> **Estado da implementação:** este documento detalha o desenho do sistema proposto, cujos núcleos de inferência, caches e estruturas atômicas já estão implementados e testados em ISO C11 ([`../v2/csrc/`](../v2/csrc/)), enquanto a orquestração completa da política executa atualmente no simulador discreto em Python via `ctypes` ([`../v2/sim_can_v2.py`](../v2/sim_can_v2.py)). A integração integral em três *threads* C e a bancada física permanecem como etapas futuras.  
> Este documento complementa o [`README.md`](../README.md) e preserva as equações completas e históricos técnicos em [`docs/specs/`](specs/). *(Nota: a tag `v2.0` marca o congelamento experimental da implementação; revisões posteriores em `main` referem-se à reorganização documental e reexecução dos testes.)*

---

## 1. Motivação e Problema de Pesquisa

O barramento **CAN (*Controller Area Network*)** interliga dezenas de **ECUs (*Electronic Control Units*)** em modo *broadcast*, sem autenticação de origem nem criptografia. O trabalho de referência de **Araujo-Filho *et al.* (2021)** demonstrou que um **IPS (*Intrusion Prevention System*)** autônomo de baixo custo — sem modificar as ECUs existentes — pode inspecionar apenas os primeiros 5 bytes de dados (`D0..D4`) de um quadro CAN 2.0A (`500 kbps`, `DLC = 8`) e, antes do **EOF (*End of Frame*)**, injetar um *Active Error Flag* (6 bits dominantes consecutivos) para invalidar o quadro malicioso ainda durante a transmissão.

Apesar de eficaz contra ataques evidentes, levar essa abordagem a cenários mais realistas expõe **quatro limitações fundamentais**:

1. **Risco de auto-indução de *Bus-Off* (*State-Freeze Latch-Up*):** no padrão CAN 2.0A (ISO 11898), erros de transmissão acumulam no **TEC (*Transmit Error Counter*)** da ECU emissora (normalmente `+8` por erro de transmissão), levando-a ao estado ***Bus-Off*** (desconexão temporária da rede) ao ultrapassar `255`. Quando um detector com estado comete falsos positivos consecutivos, o bloqueio impede a atualização da própria memória, podendo travar o detector e derrubar uma ECU legítima.
2. **Adulteração exclusiva dos últimos bytes (sufixo `D5..D7`):** no instante em que o 5º byte (`D4`) termina de chegar, os 3 bytes finais ainda não foram transmitidos no fio. Um atacante que copia um prefixo legítimo (`D0..D4`) e altera apenas `D5..D7` passa despercebido por qualquer IPS restrito a 5 bytes.
3. **Ataques furtivos dentro da faixa válida (*in-cadence / in-range*) e entre IDs (*Cross-ID*):** detectores estáticos que avaliam quadros isolados não detectam manipulações que preservam a periodicidade esperada e a faixa `[min, max]` de cada byte — seja alterando suavemente a trajetória de um único ID (degrau, rampa, *replay* cadenciado), seja congelando um sinal em contradição com outros subsistemas correlacionados do veículo (ex.: velocidade de roda vs. RPM).
4. **Avaliação realista de impacto físico no barramento:** avaliar modelos apenas com embaralhamento aleatório e *F1-score* pós-recepção oculta a exposição inicial de quadros de ataque, os prazos reais de aborte antes do EOF e a disrupção causada ao tráfego benigno.

> **Questão central:** *Como integrar contexto temporal causal (intra-ID e entre IDs), auditoria tardia de sufixo e uma política graduada de decisão em um IPS ativo pré-EOF de baixo custo, ampliando a prevenção contra ataques furtivos dentro das janelas reais do CAN 2.0A e controlando o risco de disrupção de ECUs legítimas?*

---

## 2. Decisões de Design da Arquitetura Integrada

O fluxo geral em **4 fases (`A`, `B1`, `B2`, `C`), 3 *threads* e 4 caches** está resumido no [`README.md`](../README.md). Abaixo estão os mecanismos-chave que sustentam esse desenho como um sistema único integrado:

* **Motor estático quantizado (`Q8.8`) sem ponto flutuante no caminho crítico:** o *Isolation Forest* de 5 bytes foi portado para **ISO C11** com nós compactos de 8 bytes, limiares em `uint8_t` (mantendo `0` divergências de ramificação em `2,94` milhões de avaliações frente ao modelo original) e acumulação inteira em ponto fixo `Q8.8` sem chamadas a `exp2()`, reduzindo a pegada de memória em `3,5×`.
* **Decisão graduada em 3 zonas e Invariante Anti-*Latch-Up*:** em vez de um corte binário único, a Fase B1 classifica o quadro em `ALLOW`, `SOFT_SUSPECT` ou `HARD_ANOMALY`. Alertas derivados exclusivamente de estado/histórico (cadência `Δt`, predição `AR(4)` ou atenção *Cross-ID*) **nunca** disparam bloqueio imediato (`HARD_ANOMALY`) em `D4` — eles promovem o quadro no máximo a `SOFT_SUSPECT` para confirmação na Fase C, aceitando exposição controlada do 1º quadro (*First-Frame Exposure*, `FFE`) para eliminar o ciclo de travamento que induz *Bus-Off* benigno.
* **Três caches seguras ao sufixo em ISO C11:** a Thread 1 apenas lê as caches via *Seqlock* sobre palavras atômicas `_Atomic uint32_t` (com política *Fail-Closed* sob contenção, evitando laços bloqueantes de *spin*) e *SPSC Triple Buffers*, enquanto a Thread 2 é a **única escritora** pós-EOF (`ips_caches_c11.h` impõe via `_Static_assert` atômicas de 8 e 32 bits sempre livres de *lock* no alvo de compilação):
  1. `ALLOW`: indexada pelo prefixo de 5 bytes e vinculada ao sufixo esperado (`D5..D7`); qualquer divergência detectada na Fase B2 revoga a permissão e coloca o prefixo em quarentena;
  2. `BLOCK_PREFIX`: bloqueia rapidamente em `D4` prefixos maliciosos já confirmados;
  3. `BLOCK_FULL`: chave exata de **75 bits** (`CAN ID` de 11 bits + 8 bytes completos), permitindo bloquear ainda antes do EOF (na Fase B2, após `D7`) a reincidência de ataques que adulteram apenas `D5..D7`.
* **Predição temporal intra-ID consciente do protocolo CAN (`AR(4)` `int16`):** executada pela Thread 1 aproveitando a janela de processamento disponível de `60 µs` da Fase A (durante a transmissão de `D0..D4`), prevê os próximos bytes a partir dos últimos 4 quadros benignos do mesmo ID. Na calibração sobre o treino, o sistema classifica automaticamente o regime de cada byte — aplicando **diferença circular (`mod 256`)** em contadores modulares (`255 → 0`) e excluindo bytes multiplexados ou de ruído puro da predição temporal (substituídos por guarda simples de faixa).
* **Micro-Atenção *Cross-ID* sobre `PerIdKVCache` (módulo opcional):** para detectar manipulações suaves que contradizem outros subsistemas físicos, o sistema mantém uma tabela indexada por ID (até 128 entradas, sem descarte entre IDs conhecidos — evitando que mensagens rápidas de `10 ms` expulsem parceiros lentos de `100–250 ms` como ocorre em filas FIFO globais). A atenção pondera os parceiros disponíveis via *softmax* com **decaimento logarítmico pela idade** de cada leitura, renormalizando automaticamente quando algum parceiro silencia.
* **Salvaguardas operacionais na Fase C:** (i) o 2º estágio avalia exclusivamente um ***snapshot* causal imutável** capturado no instante do quadro, bloqueando qualquer vazamento de quadros futuros; (ii) exige confirmação em dois quadros suspeitos (histerese `k = 2`) antes de armar um guarda temporário curto por ID; (iii) o módulo *Cross-ID* só atua com **`≥ 2` parceiros frescos simultâneos**, mascara temporariamente IDs sob suspeita para evitar falsos positivos em cascata e só é habilitado em IDs/bytes aprovados por teste estatístico rigoroso.

---

## 3. Metodologia Experimental, Simulador e Datasets

### 3.1 Simulador Discreto de Eventos com Modelagem Temporal e de Confinamento de Erros CAN 2.0A (`v2/sim_can_v2.py`)

As métricas operacionais deste projeto são obtidas em um simulador determinístico de eventos discretos que modela a visibilidade progressiva de bytes (sob referência nominal de `108 bits = 216 µs` a `500 kbps`, sem *bit stuffing* ou *intermission*), os prazos de decisão e o confinamento de erros do barramento CAN 2.0A:

![Fluxo do Simulador Físico CAN 2.0A](figures/simulador_can_v2.png)

Cada bloco do diagrama executa uma responsabilidade bem delimitada no ciclo de vida de cada quadro:

* **`Traço CAN` → `Fila de Eventos`:** carrega em ordem cronológica os quadros reais e injetados para uma fila de prioridade (*min-heap* ordenada por *timestamp* em nanossegundos), intercalando o tráfego original do barramento com eventuais retransmissões agendadas por erros anteriores. Quadros originados por uma ECU que esteja temporariamente desconectada (*Bus-Off*) são descartados na entrada.
* **`Canal & Prazos CAN` ↔ `Sistema IPS Proposto`:** simula a chegada progressiva dos bits no fio (`500 kbps`, `DLC = 8`) e entrega ao bloco do IPS apenas o que já existe fisicamente em cada instante: o `CAN ID` na Fase A (orçamento `≤ 60 µs`, com eventual excesso somado fisicamente ao tempo de `D4` como *spillover*), o prefixo `D0..D4` na Fase B1 (prazo nominal de `84 µs` até início do EOF / `86 µs` até o 1º bit do EOF) e o sufixo `D5..D7` na Fase B2 (prazo nominal de `36 µs` / `38 µs`). O IPS devolve a decisão junto com a latência medida (`exec_ns`).
* **Decisão `Aborte Pré-EOF?`:** o aborte só é efetivado se o IPS decidir bloquear **dentro do prazo físico** da fase correspondente (qualquer estouro registra *deadline miss* e impede o aborte).
  * **Ramo `Sim: Error Flag (TEC += 8)` → `Estado das ECUs`:** o quadro é invalidado no fio. Quando o aborte acontece em `D4` (`BLOCK_D4`), os bytes `D5..D7` são ocultados do fluxo do simulador e nunca chegam à Fase B2 nem à Fase C. Na regra adotada pelo modelo para abortos simulados, a ECU emissora tem seu `TEC` incrementado (`+8`, ressalvado que o padrão CAN 2.0A real possui exceções específicas), transitando pelos estados simulados (*Error Active* `< 128`, *Error Passive* `≥ 128` e *Bus-Off* `> 255`, utilizando um período configurável de recuperação de `50 ms` como hipótese do simulador — e não uma duração fixa imposta pela norma ISO 11898). Enquanto a ECU benigna permanecer ativa, o quadro abortado retorna à `Fila de Eventos` pela seta tracejada de **`Retransmissão benigna`**; caso entre em *Bus-Off* ou esgote as tentativas, registra perda permanente e eventos de erro (`BO / Perda`). O simulador suporta tanto o isolamento da ECU atacante (`separate_attacker_ecu`) quanto o agrupamento compartilhado de múltiplos IDs em uma mesma ECU física (`MultiECU8`).
  * **Ramo `Não` → `Entrega Pós-EOF`:** o quadro conclui o EOF normalmente no barramento, decrementa o `TEC` da ECU emissora (`−1`, com piso zero), dispara a verificação assíncrona da **Fase C** (sobre o *snapshot* causal congelado no instante do quadro) e contabiliza exposição inicial (`FFE`) caso se trate de um quadro malicioso.
* **`Métricas`:** consolida conjuntamente a eficácia de segurança (`Prev%` global e em divergência `|diff| ≥ 3`, `FFE`), o impacto em disponibilidade (`Disr1st%`, `PermLoss%`, `BenBO`) e o cumprimento dos prazos em tempo real (`deadline misses` por fase).

### 3.2 Datasets Públicos Originais e Ataques Furtivos Causais

A avaliação combina **quatro bases públicas reais (`DLC = 8`)** com **injeções causais controladas** sobre os traços reais (construídas para testar ataques que não existem com variedade suficiente nos logs públicos originais):

* **Datasets públicos reais (colocados localmente em `datasets/`):**
  1. **Car-Hacking Dataset (HCRL — *Fuzzing*, *Drive Gear*, *RPM Gauge*, *DoS*):** <https://ocslab.hksecurity.net/Datasets/car-hacking-dataset>
  2. **Automotive CAN Bus Intrusion Dataset v2 (4TU.ResearchData — *Prototype Speedometer*, *Opel Astra* e *Renault Clio*):** <https://doi.org/10.4121/uuid:b74b4928-c377-4585-9432-2004dfa20a5d>
* **Ataques furtivos injetados sobre o traço real (*Opel Astra* e *Renault Clio*, Bloco 3):**
  Para visualizar por que ataques furtivos escapam de detectores estáticos, a figura abaixo compara diretamente o **sinal benigno real** (linha azul contínua) com o **sinal alterado pelo injetor** (linha vermelha tracejada), sempre dentro da **faixa `[min, max]` observada no treino** (faixa cinza):

![Ataques Furtivos Causais: Sinal Original vs. Alterado](figures/ataques_furtivos_sinais.png)

* **Painéis (a)–(c) — Ataques intra-ID (`0x0C5:D1`):** preservam exatamente a cadência (`R_dt = 0`) e permanecem 100% dentro do intervalo válido do treino — incluindo o *wrap-around* natural de `255 → 0` visível no painel (c).
* **Painéis (d)–(f) — Ataques *Cross-ID* (`0x0C9:D4`):** manipulam apenas 1 byte de forma suficientemente suave para parecer plausível ao olhar aquele ID isoladamente (congelamento em platô perfeitamente plano, deriva de `±1` byte abaixo do limiar do `AR(4)` e *replay* com rampa de entrada de 3 quadros), mas contradizem o estado físico dos demais subsistemas do carro.

### 3.3 Protocolo Anti-Vazamento e Verificação de Concorrência

* **Particionamento estritamente cronológico (zero embaralhamento):** cada base é dividida em blocos contíguos — **Bloco 1** (treino), **Bloco 2** (calibração de limiares) e **Bloco 3** (teste cego). Para o módulo *Cross-ID*, o Bloco 1 é subdividido em **quatro fatias cronológicas disjuntas** (ajuste de pesos, parada antecipada/poda, portão estatístico tocado uma única vez sobre o modelo congelado, e calibração de escala).
* **Controle estatístico contra correlações espúrias:** no módulo *Cross-ID*, cada byte candidato passa por teste de permutação circular em blocos via FFT (`B = 2.000`, deslocamento efetivo mínimo `≥ 5,0 s` garantindo preservação da autocorrelação) seguido de controle de **Taxa de Falsas Descobertas (`BH-FDR`, `q = 0,01`)** e checagem de estacionariedade no Bloco 2.
* **Inferência e verificação de engenharia:** os ganhos pareados de *Cross-ID* usam **bootstrap hierárquico em 2 estágios (`cenário → episódio`, IC 95%)**. Os cenários concorrentes exercitados em `v2/csrc/test_c11_tsan.c` (incluindo teste de estresse com `200.000` quadros concorrentes em três *threads* POSIX e `13.333` avaliações no `PerIdKVCache`, sob `_Static_assert` para atômicas de 8/32 bits *lock-free* no alvo compilado) foram aprovados em `6/6` verificações sob **ThreadSanitizer (`TSan`)**, **AddressSanitizer (`ASan`)** e **UBSan**, sem constituir prova formal matemática de ausência de *starvation*. No plano funcional, todas as `9/9` suítes locais em Python (`v2/run_all_tests.py` → [`v2/results/unit_tests_report.json`](../v2/results/unit_tests_report.json)) estão aprovadas após a reorganização do repositório, e o CI no GitHub Actions ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) executa o build C11, os `6/6` testes sob sanitizadores, as `5` suítes contratuais autocontidas (sem dependência dos CSVs externos) e a checagem dos JSONs.

---

## 4. Principais Resultados Experimentais

### 4.1 Prevenção Geral, Ataques Furtivos Intra-ID e Disponibilidade Benigna

![Resultados de Prevenção e Disponibilidade Benigna](figures/resultados_preven_e_disp.png)

* **Cobertura de ataques clássicos e sufixo (painel a):** o sistema preserva prevenção elevada em ataques reais (`99,1%` no *Speedometer*, `99,6%–100%` em *Replay*/*DoS* e `82,5%–99,9%` em *Fuzzing*) e eleva a proteção contra adulteração recorrente nos últimos 3 bytes (`D5..D7`) de `0,0%` para **`89,5%`** via cache exata de 75 bits na Fase B2 (permanecendo em `0,0%` quando o prefixo muda a cada quadro, limite físico de observabilidade em `D4`).
* **Ataques furtivos intra-ID (painel a):** com o preditor `AR(4)` `int16` e confirmação no 2º estágio, a prevenção em ataques *in-cadence/in-range* saltou de `0,0%–4,1%` para **`84,2%`** (*Step*), **`82,8%`** (*Ramp*) e **`83,3%`** nos trechos ativos de *Stale Replay* (`33,3%` global, descontando trechos em que o sinal gravado coincide com o real) — superando as variantes MLP avaliadas em precisão, latência e simplicidade.
* **Disponibilidade das ECUs (painel b):** a Invariante Anti-*Latch-Up* reduziu em **`22,3×`** os eventos de *Bus-Off* benigno no traço *Opel Astra* benigno (`3.272 → 147` em 80k quadros), enquanto a combinação de predição temporal e histerese `k = 2` **cortou pela metade** a disrupção benigna na 1ª tentativa em *Replay* (`1,89% → 0,98%`) e *DoS* (`2,59% → 1,27%`).

### 4.2 Módulo *Cross-ID* (Prevenção × Disponibilidade) e Desempenho em C11

![Compromisso Cross-ID e Latência C11](figures/resultados_cross_id_e_c11.png)

* **Compromisso *Cross-ID* (painel a):** nos 13 cenários *Cross-ID* em que o detector intra-ID falhou (`0,0%–9,7%`), a micro-atenção com `PerIdKVCache` (`L3_ATTN`) obteve ganho pareado positivo sob IC 95% hierárquico nos dois veículos — **`+60,34 p.p.`** no traço *Renault Clio* (`[+28,3; +80,9]`) e **`+35,95 p.p.`** no traço *Opel Astra* (`[+14,2; +61,2]`, atingindo **`+63,9 p.p.`** no cluster principal de velocidade `0x0C9:D4`) — mantendo **`0,000%` de regressão** nos 11 controles e impacto benigno mínimo (`+0,083 p.p.` no *Opel Astra* e `+0,000 p.p.` no *Renault Clio*), desligando-se automaticamente (`0` IDs habilitados) em *Speedometer* e *Car-Hacking*.
* **Por que `PerIdKVCache` e *softmax* dinâmico importam (painel a):** trocar `PerIdKVCache` por uma fila global `FIFO-16` derrubou o ganho de `+35,95` para **`+1,05 p.p.`** no *Opel Astra* (`34×` pior) devido à expulsão de parceiros lentos por IDs rápidos. Já o baseline linear (`L3_LINEAR`) atingiu maior prevenção bruta no *Opel Astra* (`+50,93 p.p.`), mas fez a disrupção benigna explodir em **`+11,03 p.p.`** (`3.875` eventos de *Bus-Off* em 150k quadros benignos) quando parceiros silenciaram ou expiraram — provando que a vantagem da atenção está no **compromisso superior entre prevenção e disponibilidade**.
* **Custo de tempo real e memória em C11 (painel b):** em `CLOCK_MONOTONIC_RAW` (host Linux), todas as rotinas C11 do caminho crítico operam com margem superior a uma ordem de grandeza abaixo dos prazos físicos (`BLOCK_FULL P99 = 106 ns`, `AR(4) P99 = 61 ns`, `Cadência + R_L1 P99 = 151 ns`, `Micro-Atenção Fase A P99 = 2,15 µs`, `iForest Q8.8 P99 máx. = 15,87 µs`), consumindo **`< 480 KiB`** de RAM no caminho crítico C11 e registrando **`0` estouros de prazo modelados** nas `204` simulações acumuladas.

---

## 5. Limites Explícitos e Fronteiras de Escopo

1. **Envelope do módulo *Cross-ID*:** sob o protocolo estrito sem reajuste posterior de partições, `L3_ATTN` ficou abaixo do critério pré-registrado mais rígido (`+50 p.p.` simultâneos nos dois veículos) no *Opel Astra* (`+35,95 p.p.`) porque um ID lento (`0x3F9:D3`) frequentemente operava sem dois parceiros frescos simultâneos e foi suprimido conservadoramente (`0%` de prevenção, sem falsos bloqueios). O módulo *Cross-ID* é, portanto, caracterizado como um **módulo opcional eficaz em clusters com `≥ 2` parceiros frescos**.
2. **Limites físicos de prevenção pré-EOF:** ataques furtivos tratados no modo assíncrono preservam exposição do 1º quadro do surto (`FFE ≥ 1`); adulterações de sufixo sob prefixo distinto a cada quadro são fisicamente indetectáveis antes de `D7`; e ataques coordenados que forjem simultaneamente todos os IDs de um mesmo cluster físico fogem ao escopo da detecção passiva por correlação.
3. **Simulação integrada vs. sistema embarcado completo:** os núcleos críticos estão implementados e testados em ISO C11, mas a orquestração completa da política roda atualmente no simulador discreto em Python via `ctypes` (cujo 2º estágio assíncrono possui orçamento próprio de memória em megabytes, distinto dos `< 480 KiB` do caminho crítico C11). Além disso, medições em host Linux não equivalem a uma garantia formal de **WCET (*Worst-Case Execution Time*)** em microcontrolador *bare-metal*, e os testes com `TSan`/`ASan`/`UBSan` cobrem apenas os caminhos executados (não equivalendo a prova formal de ausência de *starvation* ou garantia *lock-free* universal fora da plataforma com suporte a atômicas de 8/32 bits).
4. **Restrição física de controladores SPI (`MCP2515`):** controladores CAN tradicionais via SPI só disponibilizam o quadro completo após o EOF e não permitem injetar 6 bits dominantes no meio de um quadro alheio. Uma implementação física real exige captura e atuação *bit-level* diretamente no transceptor via **PIO de MCU** (ex.: `RP2040`), microcontrolador dedicado ou **CPLD/FPGA**.

---

## 6. Próximos Passos

1. **Ampliação de datasets e baselines externos:** avaliar exatamente o mesmo *pipeline* no dataset público **ROAD (ORNL)** (distinguindo seus ataques de *fuzzing*/fabricação coletados em dinamômetro das variantes de *masquerade* por pós-processamento) e incluir comparações controladas contra referências recentes da literatura (como abordagens estatísticas em ECU e detectores temporais/correlacionais sob o mesmo protocolo cronológico).
2. **Serviço concorrente integral em C e bancada física:** portar a orquestração da política hoje em Python para um serviço completo em 3 *threads* C e validar em bancada física isolada a captura *bit-level* em `CAN_RX` e a injeção pré-EOF de *Error Flag* em `CAN_TX` com medição em osciloscópio e contabilização real de ciclos de clock.
3. **Suporte a `DLC` variável e CAN-FD:** estender a modelagem atual (`CAN 2.0A`, `DLC = 8`) para comprimentos de carga útil arbitrários e analisar a viabilidade de detecção em taxas aceleradas de dados (CAN-FD).

---

### Documentação Técnica Complementar
* **Vitrine e comandos de reprodução:** [`README.md`](../README.md)
* **Revisão da literatura pós-2021:** [`docs/revisao_bibliografica_can_ips.md`](revisao_bibliografica_can_ips.md)
* **Especificação matemática, estruturas C11 e concorrência:** [`docs/specs/v2_arquitetura_matematica.md`](specs/v2_arquitetura_matematica.md)
* **Contratos TDD (`T1–T11`) e protocolo *Cross-ID*:** [`docs/specs/marco3_spec.md`](specs/marco3_spec.md)
* **Histórico cronológico de desenvolvimento e experimentos:** [`docs/specs/v2_roadmap.md`](specs/v2_roadmap.md)
* **Replicação inicial da disciplina (arquivo legado):** [`legacy_v1/README.md`](../legacy_v1/README.md)
