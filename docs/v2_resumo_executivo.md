# Evolução do CAN-IPS (`v2.0`): Contexto Temporal Causal e Prevenção Ativa Pré-EOF sob Restrições Reais do Barramento

**Autor:** Bruno Antonio dos Santos Bezerra (`basb@cin.ufpe.br`) — Centro de Informática (CIn), Universidade Federal de Pernambuco (UFPE)  
**Repositório (`main` / tag `v2.0`):** <https://github.com/BrunoMog/can-intrusion-prevention-replication>  
**Base congelada (tag `v1.0`, commit `c20022d`):** Replicação metodológica e prova de conceito em dois estágios desenvolvida na disciplina CIN0114 a partir de *Araujo-Filho et al.*, *"An Efficient Intrusion Prevention System for CAN: Hindering Cyber-Attacks With a Low-Cost Platform"*, IEEE Access, 2021 ([DOI: 10.1109/ACCESS.2021.3136147](https://doi.org/10.1109/ACCESS.2021.3136147)).

> **Como ler este documento:** este texto oferece uma visão conceitual e autocontida da pesquisa desenvolvida na versão `v2.0` do projeto. Equações detalhadas, estruturas de dados em linguagem C, parâmetros de calibração e relatórios numéricos completos estão organizados nos documentos técnicos referenciados ao final de cada seção.

---

## 1. Motivação e Problema de Pesquisa

O barramento **CAN (*Controller Area Network*)** continua sendo o principal meio de comunicação entre as **ECUs (*Electronic Control Units* — Unidades de Controle Eletrônico)** de veículos modernos, mas não oferece autenticação nativa. O trabalho base de 2021 mostrou que um **IPS (*Intrusion Prevention System* — Sistema de Prevenção de Intrusão)** ativo pode inspecionar apenas os primeiros 5 bytes de dados de um quadro CAN (`D0` a `D4`) e, antes do **EOF (*End of Frame* — Fim de Quadro)**, injetar um sinal dominante de erro (*Active Error Flag*) para invalidar o quadro malicioso ainda em trânsito — tudo dentro de uma janela nominal de **`86 µs`** em barramentos operando a `500 kbps`.

A partir da replicação e da prova de conceito em dois estágios realizadas na `v1.0`, o projeto evoluiu na `v2.0` para investigar **quatro limitações físicas e metodológicas** críticas em cenários realistas de prevenção ativa:

1. **Risco de auto-indução de *Bus-Off* (*State-Freeze Latch-Up*):** no protocolo CAN 2.0A (norma ISO 11898), erros de transmissão acumulam no **TEC (*Transmit Error Counter* — Contador de Erros de Transmissão)** da ECU transmissora, levando-a ao estado ***Bus-Off*** (desconexão do barramento) ao atingir `256`. No modelo de simulação adotado, cada quadro invalidado por erro de transmissão contabiliza `+8` no TEC. Se um detector com memória temporal comete falsos positivos consecutivos, o bloqueio impede a atualização do próprio estado interno, podendo gerar um ciclo de travamento (*latch-up*) que derruba uma ECU legítima.
2. **Adulteração exclusiva dos últimos bytes (sufixo `D5..D7`):** um atacante que copia os 5 primeiros bytes de um quadro legítimo e altera apenas os 3 bytes finais passa despercebido no ponto de decisão do 5º byte, porque esses bytes ainda não chegaram ao barramento.
3. **Ataques furtivos em cadência e dentro da faixa normal (*in-cadence / in-range*):** modelos estáticos que analisam um quadro isoladamente não detectam quando um invasor respeita tanto a periodicidade esperada do identificador quanto o intervalo numérico válido de cada byte, mas manipula a trajetória física do sinal (ex.: congelando a velocidade reportada enquanto o veículo acelera).
4. **Avaliação realista de impacto no barramento:** boa parte da literatura de **IDS (*Intrusion Detection System* — Sistema de Detecção de Intrusão)** automotivo avalia quadros embaralhados aleatoriamente e reporta apenas acurácia ou *F1-score* após o fim do quadro, sem medir a disrupção causada ao tráfego legítimo, a exposição de primeiros quadros de ataque ou a ocorrência de *Bus-Off* em ECUs benignas.

> **Questão central da `v2.0`:** *É possível incorporar contexto temporal causal — tanto na evolução individual de cada identificador quanto na consistência entre identificadores físicos correlacionados — e uma política graduada de decisão em um IPS ativo pré-EOF, ampliando a prevenção de ataques furtivos dentro da janela temporal do CAN 2.0A e reduzindo o risco de disrupção de ECUs legítimas?*

---

## 2. Visão Geral da Arquitetura (Evolução em 3 Marcos)

Para isolar com clareza o ganho real de cada componente e evitar complexidade desnecessária, a `v2.0` foi estruturada em **três marcos incrementais**, cada um sujeito a critérios objetivos de validação (*gates*) antes do avanço ao marco seguinte.

O processamento acompanha a linha do tempo física de um quadro CAN 2.0A de 8 bytes (**DLC — *Data Length Code* = 8**) a `500 kbps`:

```text
Início do Quadro ─▶ Chegada do ID (Fase A: 60 µs) ─▶ 5º Byte D4 (Fase B1: 86 µs) ─▶ 8º Byte D7 (Fase B2: 38 µs) ─▶ Pós-EOF (Fase C)
                     │                                 │                              │                               │
                     ├─ Filtro rápido de ID            ├─ Caches rápidas de decisão   ├─ Auditoria do sufixo (D5..D7) ├─ Estágio 2 completo
                     ├─ Guarda de cadência (Δt)        ├─ Nível 2: predição intra-ID  ├─ Bloqueio de reincidência     │  (8 bytes + histórico)
                     └─ Nível 3: contexto entre IDs    ├─ Nível 3: resíduo entre IDs  │  de quadro completo (8 bytes) └─ Atualização segura
                        (pré-computação por parceiros) └─ Nível 0: iForest 5 bytes    └─ Quarentena se houver            das caches e estados
                                                          └─ Decisão em 3 Zonas          divergência de sufixo
```

As **três ideias arquiteturais centrais** testadas ao longo dos marcos foram:

### Marco 1 — Fundação de Tempo Real, Caches Seguras ao Sufixo e Proteção Anti-Travamento
* **Motor estático quantizado (Nível 0):** o *Isolation Forest* de 5 bytes foi portado para aritmética inteira de precisão controlada em linguagem C (ISO C11), reduzindo o consumo de **RAM (*Random Access Memory*)** sem alterar as decisões de ramificação das árvores.
* **Decisão em três zonas e separação física de atuação:** em vez de uma fronteira binária rígida, os quadros são classificados em *permitido*, *suspeito* ou *bloqueio imediato*. Quadros claramente anômalos sofrem bloqueio imediato no 5º byte; quadros ambíguos podem concluir sua transmissão no 1º evento para que o Estágio 2 inspecione todos os 8 bytes em segundo plano — contabilizando explicitamente essa **FFE (*First-Frame Exposure* — Exposição do Primeiro Quadro)**.
* **Três caches rápidas com capacidade fixa em C11:** uma tabela de permissão rápida vinculada ao sufixo esperado (com auditoria automática após o 8º byte e envio para quarentena caso o sufixo divirja), uma tabela negativa de prefixos confirmados e uma tabela negativa de quadros completos de 8 bytes (capaz de bloquear, ainda antes do fim do quadro, a reincidência de ataques que adulteram apenas o sufixo).
* **Nível 1 (Cadência + Média Móvel) e Invariante Anti-Travamento (*Anti-Latch-Up*):** monitora intervalos entre quadros e desvios em relação a uma **EMA (*Exponential Moving Average* — Média Móvel Exponencial)**. Por construção, alertas que dependem de estado interno nunca disparam bloqueio imediato direto, impedindo que um erro de estado congele o detector e leve uma ECU legítima a *Bus-Off*.

### Marco 2 — Predição Temporal Intra-ID (Nível 2)
* Para detectar manipulações furtivas dentro da faixa normal de valores de um único identificador, foram comparadas três famílias de preditores causais em C11 que estimam o próximo quadro a partir dos 4 quadros anteriores: um modelo **AR (*Auto-Regressive* — Autorregressivo)** linear em ponto flutuante e quantizado em 16 bits, uma rede **MLP (*Multi-Layer Perceptron*)** dedicada por identificador e uma MLP compacta compartilhada entre todos os identificadores.
* Durante o estudo, identificaram-se dois comportamentos reais do barramento CAN que geravam falsos positivos em preditores temporais ingênuos: bytes multiplexados (que alternam de significado ciclicamente) e contadores modulares (que dão a volta de `255` para `0`). O sistema passou a classificar automaticamente o regime de cada byte a partir dos dados de treino, aplicando diferença circular para contadores modulares e um guarda de domínio simples nos bytes excluídos.
* A decisão no Estágio 2 combina o detector estático de 8 bytes com um preditor temporal de 8 bytes e exige confirmação em dois quadros suspeitos antes de armar um guarda temporário curto por identificador, evitando que desvios isolados derrubem ECUs benignas.

### Marco 3 — Consistência Causal entre Identificadores Diferentes (Nível 3, Módulo Opcional)
* Mesmo um preditor intra-ID forte não consegue detectar quando um atacante congela suavemente um sinal (ex.: velocidade de roda) ou reproduz um trecho gravado em contradição com o restante do veículo (ex.: rotação do motor, acelerador ou outras rodas).
* Para atacar essa classe de invasão, projetou-se um mecanismo leve de **Micro-Atenção entre Identificadores (*Cross-ID Micro-Attention*)** em C11, disparado na chegada do identificador (Fase A, aproveitando os `60 µs` antes do 5º byte).
* Em vez de usar uma fila **FIFO (*First-In, First-Out*)** global — onde mensagens muito frequentes expulsam sinais lentos da memória — o Nível 3 mantém uma tabela indexada diretamente por identificador (até 128 entradas sem descarte entre identificadores conhecidos), com **decaimento contínuo de peso pela idade** da última leitura de cada parceiro.
* **Salvaguardas de segurança operacional:** (i) o Estágio 2 avalia exclusivamente uma fotografia congelada (*snapshot*) do contexto no instante de chegada do quadro, impedindo vazamento de informação futura; (ii) um identificador sob suspeita é temporariamente mascarado na predição de seus parceiros para evitar efeito cascata de falsos positivos; (iii) o mecanismo só atua quando há **pelo menos dois parceiros válidos e recentes** (evitando culpar o nó errado em um empate 1-contra-1 quando um parceiro silencia — um requisito mínimo de suporte contextual, sem reivindicar tolerância bizantina formal); e (iv) a habilitação é estritamente seletiva por identificador e por byte, desligando-se automaticamente em veículos ou sinais sem acoplamento físico comprovado.

*Detalhes matemáticos e de implementação:* [`docs/v2_arquitetura_matematica.md`](v2_arquitetura_matematica.md) e [`docs/marco3_spec.md`](marco3_spec.md).

---

## 3. Metodologia Experimental e Garantia de Rigor

Todo o protocolo da `v2.0` foi desenhado para eliminar fontes clássicas de otimismo artificial:

* **Separação estritamente cronológica (zero embaralhamento e zero vazamento):** cada conjunto de dados é dividido em blocos contíguos no tempo — **Bloco 1** (treino), **Bloco 2** (calibração de limiares em dados normais separados) e **Bloco 3** (teste cego contínuo). No Marco 3, o Bloco 1 foi ainda subdividido em **quatro fatias cronológicas disjuntas** (ajuste de pesos, parada antecipada/poda de parceiros, validação estatística e calibração de escala), garantindo que a validação estatística toque seus dados uma única vez sobre o modelo já congelado.
* **Controle estatístico contra correlações espúrias:** no Nível 3, um byte só é habilitado se demonstrar poder preditivo fora da amostra e sobreviver a um teste de permutação circular em blocos (preservando a autocorrelação temporal com deslocamento efetivo mínimo de `5,0 s`), seguido de controle global de múltiplas hipóteses por **FDR (*False Discovery Rate* — Taxa de Falsas Descobertas)** via procedimento de Benjamini-Hochberg (`q = 0,01`).
* **Simulador com semântica física fiel do CAN 2.0A:** quadros abortados no 5º byte não expõem os bytes `D5..D7` ao Estágio 2; o contador de erros (`TEC`) e os estados *Error Passive* e *Bus-Off* são rastreados separadamente para o invasor e para as ECUs benignas (incluindo análise de sensibilidade agrupando múltiplos identificadores em uma mesma ECU física).
* **Conjuntos de dados avaliados (`DLC = 8`):** quatro bases públicas independentes — *Car-Hacking* (*Fuzzing*), *Prototype Speedometer*, *Opel Astra* e *Renault Clio* (4TU.ResearchData) — complementadas por injetores causais de ataques furtivos (degrau, rampa lenta, congelamento em platô, deriva sub-limiar, *replay* contraditório e silenciamento de parceiro) cuja evasão ao marco anterior é comprovada antes da avaliação do marco seguinte.
* **Verificação de engenharia e concorrência:** todas as estruturas concorrentes C11 foram testadas em três *threads* reais sob **TSan (*ThreadSanitizer*)**, **ASan (*AddressSanitizer*)** e **UBSan (*UndefinedBehaviorSanitizer*)** (`6/6` aprovados), complementadas por 9 suítes locais de testes em Python (`9/9` aprovadas no relatório versionado) e **CI (*Continuous Integration* — Integração Contínua)** no GitHub Actions executando o *build* C11, os 6 sanitizadores, as 5 suítes contratuais independentes de datasets externos e a checagem de integridade dos relatórios.

---

## 4. Principais Resultados Empíricos

Todos os tempos abaixo foram medidos diretamente nas rotinas C com relógio monotônico de alta resolução (`CLOCK_MONOTONIC_RAW`), reportando o **P99 (percentil 99 de latência)**. Em todas as execuções dos Marcos 1, 2 e 3 (`204` simulações ao todo), houve **zero estouros de prazo** nas janelas de decisão medidas.

| Marco / Solução | Principal Resultado de Segurança (Prevenção) | Impacto em Disponibilidade e Custo Medido em C |
| :--- | :--- | :--- |
| **Marco 1**<br>*(Nível 0 quantizado + Nível 1 + 3 Caches)* | Prevenção de `96,6%` a `100%` em ataques reais (*Replay*, **DoS** — *Denial of Service* / Negação de Serviço — e *Speedometer*), `82,5%` a `99,9%` em *Fuzzing* e **`89,5%`** contra adulteração recorrente de sufixo (em contrapartida a `0,0%` quando o prefixo varia a cada quadro, confirmando o limite físico de 5 bytes). A proteção anti-travamento reduziu eventos de *Bus-Off* benigno em **`22,3×`** (`3.272 -> 147`). | `0` divergências de ramificação em `2,94` milhões de quadros (`3,5×` menos RAM); `iForest` `P99 = 5,8–15,1 µs`; consulta de quadro completo no 8º byte `P99 = 77–108 ns`; RAM do caminho crítico em C: `190–347 KiB`. |
| **Marco 2**<br>*(AR linear 16 bits — vencedor)* | Nos ataques furtivos *in-cadence/in-range* (1 byte alterado no *Opel Astra*), a prevenção saltou de `0,0%–4,1%` (Marco 1) para **`84,2%`** (degrau), **`82,8%`** (rampa) e **`83,3%`** nos trechos ativos de *replay* cadenciado (`33,3%` global), preservando integralmente os ataques reais e superando as variantes MLP no equilíbrio custo-benefício. | **Reduziu pela metade** a disrupção de tráfego benigno em *Replay* (`1,89% -> 0,98%`, *Bus-Off* benigno `766 -> 391`) e *DoS* (`2,59% -> 1,27%`); latência na Fase B1 `P99 = 54–61 ns`; RAM total do caminho crítico em C: `403 KiB`. |
| **Marco 3**<br>*(Micro-Atenção entre IDs — módulo opcional)* | Nos 13 cenários *Cross-ID* em que o Marco 2 falhou (`0,0%–9,7%`), obteve ganho estatisticamente positivo nos dois veículos sob **IC 95% (intervalo de confiança de 95%)** hierárquico (cenário → episódio): **`+60,34 p.p.`** no *Renault Clio* (`IC 95% [+28,3; +80,9]`) e **`+35,95 p.p.`** no *Opel Astra* (`IC 95% [+14,2; +61,2]`, chegando a **`+63,9 p.p.`** no cluster principal de velocidade). Nos quadros com desvio fisicamente observável (≥ 3 bytes) e suporte ≥ 2 parceiros, a prevenção atingiu **`86,9%` a `100,0%`**. | **`0,000%`** de regressão nos 11 controles dos Marcos 1 e 2; **`0`** IDs habilitados (desligamento limpo) no *Speedometer* e no *Car-Hacking*; acréscimo de disrupção benigna de apenas `+0,083 p.p.` (*Opel Astra*) e `+0,000 p.p.` (*Renault Clio*); Fase A `P99 = 367 ns` (*Opel*) / `2,15 µs` (*Clio*) — muito abaixo de `60 µs`; RAM adicional: `73.960 bytes` (`72,2 KiB`; `< 480 KiB` no total). |

**O que os estudos de ablação do Marco 3 demonstraram claramente:**
* **Tabela por identificador vs. fila FIFO global (com exatamente os mesmos pesos treinados):** substituir a tabela indexada por uma fila FIFO de 16 posições derrubou o ganho médio de `+35,95` para `+1,05 p.p.` no *Opel Astra* (`34×` pior) e de `+60,34` para `+14,48 p.p.` no *Renault Clio* (`4,2×` pior), provando que mensagens rápidas expulsam parceiros lentos quando se usa memória FIFO.
* **Atenção dinâmica (*softmax*) vs. modelo linear fixo:** um preditor linear de regressão com imputação pela média obteve boa detecção, mas fez a disrupção benigna do *Opel Astra* explodir de `2,25%` para **`13,28%`** (`+11,03 p.p.`, elevando *Bus-Off* benigno de `565` para `3.875`), enquanto a atenção renormalizou dinamicamente sobre os parceiros disponíveis mantendo `+0,083 p.p.`.

*Registros experimentais completos:* [`docs/v2_roadmap.md`](v2_roadmap.md) e os relatórios JSON em [`v2/results/`](../v2/results/).

---

## 5. Limites Explícitos e Fronteiras de Escopo

Para preservar total transparência científica, quatro limitações permanecem explicitamente declaradas na `v2.0`:

1. **Envelope operacional do Nível 3:** sob o protocolo estrito de quatro fatias no Bloco 1 (sem reajustar divisões de dados para otimizar resultado), o Nível 3 ficou abaixo do critério pré-registrado mais rígido do projeto (`+50 p.p.` simultâneos nos dois veículos) devido a um identificador lento do *Opel Astra* cujo segundo parceiro frequentemente expirava, levando a política de suporte mínimo (`>= 2` parceiros) a suprimir a atuação conservadoramente (`0%` de prevenção, mas sem falsos bloqueios). Por isso, o Nível 3 é caracterizado honestamente como **módulo opcional eficaz para clusters com dois ou mais parceiros frescos simultâneos**, e não como solução universal para qualquer sinal CAN.
2. **Limites físicos de detecção pré-EOF:** ataques furtivos no modo assíncrono preservam exposição do 1º quadro do surto (`FFE >= 1`); adulterações de sufixo sob prefixo diferente a cada quadro são indetectáveis antes do 8º byte; e ataques coordenados que forjem simultaneamente todos os identificadores de um mesmo cluster físico fogem ao escopo de verificação passiva entre sinais.
3. **Simulação integrada vs. sistema embarcado completo:** embora os núcleos de inferência e caches estejam implementados em C11 e verificados com sanitizadores, a orquestração completa da política opera hoje em um simulador determinístico de eventos discretos em Python (não como serviço multithread integral em C). As medições em Linux não-tempo-real validam o custo das rotinas C isoladas, mas não equivalem a uma garantia formal de **WCET (*Worst-Case Execution Time* — Tempo de Execução no Pior Caso)** em hardware automotivo.
4. **Restrição física do controlador `MCP2515`:** controladores CAN tradicionais via **SPI (*Serial Peripheral Interface*)**, como o `MCP2515`, armazenam o quadro inteiro internamente e só notificam o processador após o `EOF`, não permitindo ler os 5 primeiros bytes em trânsito nem injetar bits dominantes arbitrários no meio de um quadro alheio. Uma validação em bancada física exigirá captura bit a bit diretamente no pino de recepção do transceptor e acionamento direto na linha de transmissão, utilizando recursos como **PIO (*Programmable Input/Output*)** em microcontroladores dedicados (**MCU — *Microcontroller Unit***, ex.: `RP2040`/`STM32`) ou lógica programável (**CPLD** — *Complex Programmable Logic Device* / **FPGA** — *Field-Programmable Gate Array*).

---

## 6. Próximos Passos Rumo à Publicação

A arquitetura da `v2.0` atingiu maturidade suficiente para ser **congelada sem a criação de novos níveis de detecção**. Para elevar este protótipo de pesquisa ao patamar de submissão a um bom congresso ou periódico científico, os próximos passos concentram-se em consolidar evidências e reprodutibilidade:

1. **Ampliar a diversidade experimental:** avaliar exatamente o mesmo *pipeline* (sem alteração arquitetural) no conjunto público **ROAD (*Real ORNL Automotive Dynamometer*)**, que disponibiliza tráfego real de um veículo (`> 3,5 h`) e diferentes categorias de ataques — incluindo *fuzzing* e fabricação fisicamente verificados, ataques avançados e variantes de *masquerade* simuladas por pós-processamento — além de investigar a generalização entre diferentes sessões de condução (respeitando sua limitação a um único veículo e o fato de que layouts proprietários **DBC — *Database CAN*** variam entre fabricantes).
2. **Comparação controlada com referências externas recentes:** além das ablações internas (fila FIFO e regressão linear), incluir ao menos uma abordagem correlacional recente da literatura de detecção automotiva (por exemplo, baseada em *autoencoder* ou predição multivariada) executada sob exatamente o mesmo particionamento cronológico e o mesmo simulador físico CAN 2.0A.
3. **Pacote de reprodução e manuscrito focado na contribuição central:** redigir um artigo novo centrado na tese mais forte do trabalho — *como o contexto causal intra e inter-ID melhora a prevenção ativa pré-EOF sob restrições reais de latência, observabilidade parcial e confinamento de erros do CAN 2.0A* — acompanhado de um pacote científico reproduzível (ambiente fixado, instruções de obtenção dos datasets, scripts de reprodução e testes contínuos).
4. **Validação em bancada física (`v1.1`, etapa complementar ou artigo subsequente):** portar a política integrada para um serviço concorrente integral em C (três *threads* comunicando-se por anéis sem travamento) e demonstrar em bancada física isolada a captura bit a bit e a injeção de quadro de erro pré-EOF com medição em osciloscópio.

---

### Mapa Rápido da Documentação Técnica
* **Resumo executivo da primeira versão (`v1.0`):** [`docs/v1_resumo_executivo.md`](v1_resumo_executivo.md)
* **Visão geral do repositório e comandos de execução:** [`README.md`](../README.md)
* **Equações, estruturas C11 e análise de concorrência:** [`docs/v2_arquitetura_matematica.md`](v2_arquitetura_matematica.md)
* **Especificação detalhada e contratos de teste do Marco 3:** [`docs/marco3_spec.md`](marco3_spec.md)
* **Histórico completo de execução e resultados por marco:** [`docs/v2_roadmap.md`](v2_roadmap.md)
* **Revisão da literatura pós-2021:** [`docs/revisao_bibliografica_can_ips.md`](revisao_bibliografica_can_ips.md)
