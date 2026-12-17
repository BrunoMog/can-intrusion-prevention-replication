# Resumo Executivo — CAN-IPS (`v1.0`): Replicação Metodológica, Generalização e Prova de Conceito em Dois Estágios com *Dual-Cache*

**Autores:** Bruno Antonio dos Santos Bezerra (`basb@cin.ufpe.br`) e Filipe Maciel Leicht (`fml@cin.ufpe.br`) — Centro de Informática (CIn), Universidade Federal de Pernambuco (UFPE)  
**Contexto:** Projeto da disciplina CIN0114 (*Técnicas de Ataque e Detecção de Intrusão*), congelado na tag `v1.0` (commit `c20022d`)  
**Artigo-base replicado:** *P. F. de Araujo-Filho et al.*, *"An Efficient Intrusion Prevention System for CAN: Hindering Cyber-Attacks With a Low-Cost Platform"*, IEEE Access, vol. 9, pp. 166855–166869, 2021 ([DOI: 10.1109/ACCESS.2021.3136147](https://doi.org/10.1109/ACCESS.2021.3136147))  
**Relatório técnico completo (15 páginas, IEEEtran):** [`relatorio/relatorio_can_ips.pdf`](relatorio/relatorio_can_ips.pdf)  
**Sistema atual (`v2/`):** [`docs/visao_geral_sistema.md`](../docs/visao_geral_sistema.md)

> **Como ler este documento:** este texto sintetiza, de forma conceitual e autocontida, a primeira versão do projeto (`v1.0`, preservada nesta pasta `legacy_v1/`) — cobrindo a replicação do artigo-base, a generalização em um segundo conjunto de dados independente, a proposta de melhoria em dois estágios com *Dual-Cache* e os limites identificados que motivaram diretamente a arquitetura atual em [`docs/visao_geral_sistema.md`](../docs/visao_geral_sistema.md).

---

## 1. Motivação e Escopo da `v1.0`

O barramento **CAN (*Controller Area Network*)** interliga dezenas de **ECUs (*Electronic Control Units* — Unidades de Controle Eletrônico)** em veículos modernos, mas opera em *broadcast* sem autenticação ou criptografia nativas. Enquanto **IDSs (*Intrusion Detection Systems* — Sistemas de Detecção de Intrusão)** passivos analisam a mensagem somente após sua recepção completa — quando o comando malicioso já foi processado pelas demais ECUs —, o artigo de referência de 2021 propôs um **IPS (*Intrusion Prevention System* — Sistema de Prevenção de Intrusão)** ativo de baixo custo baseado em aprendizado não supervisionado.

A ideia central do artigo-base é inspecionar apenas os primeiros `N = 5` bytes de dados de um quadro CAN de 8 bytes (**DLC — *Data Length Code* = 8**) ainda em trânsito no barramento a `500 kbps`. Caso o quadro seja classificado como anômalo dentro da janela física máxima de **`86 µs`** antes do **EOF (*End of Frame* — Fim de Quadro)**, o IPS injeta 6 bits dominantes consecutivos (*Active Error Flag*), invalidando o quadro no fio antes que as ECUs receptoras o validem.

A versão **`v1.0`** do projeto organizou-se em **três frentes complementares**:
1. **Replicação metodológica (`DLC = 8`) do artigo-base:** reprodução da validação cruzada de 10 *folds* dos 16 modelos não supervisionados — **iForest (*Isolation Forest*)** e **OCSVM (*One-Class Support Vector Machine*)**, variando de `1` a `8` bytes de entrada — sobre os três ataques reais do *Car-Hacking Dataset* (*Fuzzing*, *Drive Gear Spoofing* e *RPM Gauge Spoofing*), acompanhada de análise exploratória isolada e comparação estatística exploratória.
2. **Avaliação de generalização em segundo conjunto independente:** aplicação do mesmo protocolo rigoroso (sem vazamento de dados) ao ataque físico *Prototype Speedometer Spoofing* (repositório *4TU.ResearchData*), gravado em uma bancada real com painel de instrumentos Volkswagen e ECUs Arduino.
3. **Proposta de melhoria e prova de conceito em dois estágios com *Dual-Cache*:** projeto, implementação em três *threads* (com motor de inferência nativo em linguagem C validado contra o `scikit-learn`) e avaliação em um simulador cronológico de confinamento de erros CAN 2.0A para mitigar o principal risco operacional do modelo de 5 bytes: cascatas de **falsos positivos (FPs)** que conduzem ECUs legítimas ao estado ***Bus-Off***.

---

## 2. Metodologia de Replicação e Descobertas da Análise Exploratória

Para evitar qualquer vazamento de informação (*data leakage*), toda a **EDA (*Exploratory Data Analysis* — Análise Exploratória de Dados)** e a seleção de hiperparâmetros ocorreram exclusivamente nas partições de treino e validação, mantendo mais de **`12,0` milhões de quadros de teste** completamente isolados até a avaliação final:

* **Particionamento no *Car-Hacking* (Hyundai YF Sonata, `DLC = 8`):** em cada um dos três cenários (*Fuzzing*, *Drive Gear* e *RPM Gauge*), `250.000` quadros normais (divididos em 10 *folds* de `25.000`) e `25.000` quadros de ataque compõem a validação cruzada balanceada (`225.000` normais no treino; `50.000` na validação por *fold*), enquanto os `3,48` a `4,31` milhões de quadros restantes formam o conjunto de teste final com a proporção natural desbalanceada (`~86%` normal, `~14%` ataque).
* **Particionamento proporcional no *Speedometer Spoofing* (`DLC = 8`):** `25.000` quadros normais e `2.500` de ataque na validação cruzada de 10 *folds*, preservando `118.046` quadros (`114.774` normais e `3.272` ataques; `97,23%` normal) para o teste blindado.
* **Descobertas estruturais e de engenharia na replicação:**
  * **Assinaturas dos ataques via EDA e PCA (*Principal Component Analysis* — Análise de Componentes Principais):** enquanto o *Fuzzing* espalha valores aleatórios por todo o espaço de 8 bytes, os ataques de *Spoofing* (*Drive Gear* e *RPM Gauge*) injetam vetores constantes cujos primeiros bytes individuais ocorrem legitimamente em outros identificadores — tornando a anomalia visível apenas pela combinação conjunta dos bytes. Já no *Speedometer*, os dois primeiros bytes do ataque colidem com `6,31%` do tráfego normal, mas o 3º byte (`0x7E`, forçando `220 km/h` frente à faixa normal `0x00..0x1C`) separa o ataque com `0,00%` de colisão.
  * **Papel decisivo da profundidade das árvores (`max_samples`) no *Isolation Forest*:** com a subamostragem padrão da biblioteca (`256` amostras, profundidade 8), árvores rasas isolam bem o *Fuzzing*, mas falham em isolar combinações conjuntas de 5 bytes em *Spoofing* devido à multimodalidade das dezenas de identificadores do barramento. Expandir a subamostragem para `16.384` amostras (profundidade 14) reduziu drasticamente os falsos positivos necessários para `100%` de *Recall* (sensibilidade) — de `3,42%` para `1,11%` no *Drive Gear* e de `5,82%` para `0,48%` no *RPM Gauge*.
  * **Otimização exata na validação cruzada:** fatorou-se o cálculo do limiar de corte (`contamination`) em memória sem reconstruir as árvores, acelerando a busca em grade em `4×` com equivalência numérica exata, somado a leitura em *streaming* e verificação de integridade dos índices de partição por resumo criptográfico **SHA-256 (*Secure Hash Algorithm 256-bit*)**.
* **Bateria estatística exploratória:** aplicaram-se os testes de D'Agostino-Pearson, **ANOVA (*Analysis of Variance*)** de uma via, *post-hoc* de Tukey **HSD (*Honestly Significant Difference*)** e teste pareado de equivalência **TOST (*Two One-Sided Tests*)** com margem de `±1,00` ponto percentual (p.p.) frente ao modelo completo de 8 bytes — interpretados explicitamente como evidência comparativa exploratória devido à sobreposição de `9/10` dos dados de treino entre *folds*.

---

## 3. Principais Resultados da Replicação e da Generalização

### 3.1 Replicação no *Car-Hacking Dataset* (11,9 milhões de quadros de teste)

A replicação reproduziu fielmente o comportamento qualitativo e quantitativo do artigo-base: exatamente os mesmos cinco modelos (`iForest` de 1 byte e `OCSVM` de 1 a 4 bytes) ficaram abaixo do corte prático de `85%` de acurácia no *Fuzzing*, e o *Isolation Forest* superou consistentemente o `OCSVM` em precisão, *Recall* e **F1-Score** com menos bytes de entrada.

| Conjunto de Dados (Teste Blindado) | Modelo `iForest` (5 bytes — Replicação) | Modelo `iForest` (5 bytes — Artigo 2021) | Melhor Modelo Replicado (6–8 bytes) |
| :--- | :--- | :--- | :--- |
| ***Fuzzing*** (`3.476.024` quadros) | Acc `98,70%` · Prec `91,66%` · Rec `99,35%` · F1 `95,35%` | Acc `99,29%` · Prec `95,07%` · Rec `99,93%` · F1 `97,44%` | `8 bytes`: Acc `99,55%` · F1 `98,36%` |
| ***Drive Gear Spoofing*** (`4.127.977` quadros) | Acc `98,32%` · Prec `89,20%` · Rec `100,00%` · F1 `94,29%` | Acc `99,24%` · Prec `94,79%` · Rec `100,00%` · F1 `97,33%` | `6 bytes`: Acc `99,57%` · F1 `98,46%` |
| ***RPM Gauge Spoofing*** (`4.305.226` quadros) | Acc `99,14%` · Prec `94,47%` · Rec `100,00%` · F1 `97,15%` | Acc `99,85%` · Prec `98,97%` · Rec `100,00%` · F1 `99,48%` | `8 bytes`: Acc `99,58%` · F1 `98,59%` |

Na análise exploratória com TOST (`±1,00 p.p.`), o modelo de 5 bytes situou-se dentro da margem prática de equivalência frente a 8 bytes em *Fuzzing* (`-0,76 p.p.`) e *RPM Gauge* (`-0,53 p.p.`), consolidando o compromisso operacional entre detecção e a janela física de `86 µs`. Embora detectores passivos supervisionados reportados na literatura (como redes convolucionais e recorrentes em GPU) alcancem F1-Scores próximos de `99,8%–99,99%`, eles não descartam quadros em trânsito nem generalizam sem exemplos rotulados de ataques inéditos (*zero-day*).

### 3.2 Generalização no *Prototype Speedometer Spoofing* (`118.046` quadros de teste)

No segundo conjunto independente, o modelo de **3 bytes (`iForest_3F`)** atingiu **`99,12%` de acurácia, `100,00%` de *Recall*, `86,34%` de F1-Score e `99,64%` de AUC-ROC (*Area Under the Receiver Operating Characteristic Curve*)**, superando o modelo de 5 bytes (`95,45%` de acurácia, F1 `54,93%`) e o de 8 bytes (`90,88%` de acurácia, F1 `37,81%`) em `+4,10 p.p.` na média dos *folds*. O resultado revelou um fenômeno importante: quando os bytes finais são constantemente nulos (`0x00`), incluir dimensões extras **dilui** a probabilidade de as árvores sortearem o byte discriminativo, demonstrando que inspecionar menos bytes também melhora a relação sinal-ruído.

---

## 4. Proposta de Melhoria (`v1.0`): Arquitetura em Dois Estágios com *Dual-Cache*

Apesar da alta acurácia do modelo de 5 bytes, taxas residuais de `0,5%` a `1,4%` de falsos positivos criam um risco severo em um IPS ativo: cada quadro legítimo abortado no fio leva a ECU transmissora a incrementar seu **TEC (*Transmit Error Counter* — Contador de Erros de Transmissão)** e retransmitir o mesmo quadro. Como o detector de 5 bytes é determinístico e sem memória, cada retransmissão reproduz os mesmos 5 bytes e sofre novo descarte; após 32 descartes consecutivos (`TEC > 255`), a ECU legítima entra em ***Bus-Off*** e fica temporariamente fora do ar.

Para quebrar essa cascata sem extrapolar a janela crítica de `86 µs`, a `v1.0` propôs e implementou em prova de conceito uma arquitetura concorrente em **três *threads***:

```text
Quadro CAN ─▶ Coordenador + Dual-Cache (chave de 75 bits: ID + 8 bytes)
                │
                ├─ Acerto na Cache 2 (TTL = 100 ms) ──▶ Resposta imediata O(1) (ALLOW ou BLOCK)
                │
                └─ Falha na Cache 2 ──▶ Estágio 1 síncrono (iForest 5 bytes, motor em C)
                                           ├─ Normal ──▶ Libera quadro
                                           └─ Anômalo ─▶ Bloqueia + Cache 1 (deduplicação)
                                                            └─▶ Estágio 2 assíncrono (ID + 8 bytes)
                                                                   └─▶ Popula Cache 2 (resgata FPs)
```

* **Estágio 1 síncrono:** mantém o `iForest` de 5 bytes pré-carregado em C nativo (verificado contra o `scikit-learn` com diferença numérica máxima `≤ 1,11 × 10⁻¹⁶` e zero divergências de predição), preservando o bloqueio imediato de pacotes anômalos inéditos.
* **Estágio 2 assíncrono (`CAN ID` + 8 bytes):** executa fora do caminho crítico exclusivamente com *Isolation Forest*, comparando uma floresta global de 9 atributos (`CAN ID` + `D0..D7`) contra uma variante híbrida condicionada por identificador (florestas locais de 8 bytes por `CAN ID`, com *fallback* para o modelo global em IDs raros).
* **Sistema *Dual-Cache* com TTL (*Time-To-Live* — Tempo de Vida) de `100 ms`:** a **Cache 1** deduplica alertas repetidos enquanto o Estágio 2 processa o quadro (evitando reenvios redundantes em rajadas); a **Cache 2** armazena o veredito (`ALLOW` ou `BLOCK`) por `100 ms`, permitindo que retransmissões subsequentes de um falso positivo resgatado sejam liberadas em `O(1)` antes que o `TEC` atinja *Bus-Off*.

### Resultados da Prova de Conceito e Simulador Cronológico CAN 2.0A

1. **Resgate de falsos positivos no Estágio 2 (avaliação estática em cascata sobre `12,0` milhões de quadros):** a variante híbrida por identificador resgatou **`92,37%`** dos FPs no *Drive Gear* (elevando o F1-Score de `94,29%` para `99,54%`), **`87,51%`** no *RPM Gauge* (F1 de `97,15%` para `99,64%`) e **`53,42%`** no *Speedometer* (F1 de `54,93%` para `72,35%`), mantendo `100,00%` de *Recall*. No *Fuzzing*, a variante global de 9 atributos resgatou **`87,81%`** dos FPs (reduzindo de `42.200` para `5.143`; F1 de `95,35%` para `98,92%`).
2. **Mitigação de *Bus-Off* no simulador cronológico de eventos (3 *threads*, recuperação nominal de `50 ms`):**

| Conjunto de Dados | Descartes Legítimos (*Baseline* → *Dual-Cache*) | Eventos de *Bus-Off* (*Baseline* → *Dual-Cache*) | Redução de *Bus-Off* | Quadros Normais Perdidos | *Recall* de Ataque |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ***Speedometer*** | `96.074` → `35.230` | `2.984` → `1.064` | **`-64,34%`** | `20.304` → `17.311` | `100,00%` |
| ***Fuzzing*** | `834.883` → `129.319` | `26.075` → `3.338` | **`-87,20%`** | `94.505` → `7.736` (`-91,81%`) | `99,35%` |
| ***Drive Gear*** | `1.289.469` → `141.591` | `40.275` → `3.409` | **`-91,54%`** | `138.833` → `14.655` (`-89,44%`) | `100,00%` |
| ***RPM Gauge*** | `634.211` → `98.386` | `19.805` → `2.484` | **`-87,46%`** | `81.919` → `12.185` (`-85,13%`) | `100,00%` |

3. **Ablações e análise de sensibilidade (`24` execuções):**
   * **Necessidade do `TTL = 100 ms`:** sem expiração (*NoTTL*), o pico de memória das caches sob *Fuzzing* explodiu **`40,8×`** (de `11.659` para `475.761` entradas). Variar o `TTL` entre `20 ms` e `500 ms` manteve a prevenção de *Bus-Off* estável e o *Recall* de ataque rigorosamente inalterado.
   * **Gatilho de despacho (`k = 2` vs. `k = 1`):** exigir duas suspeitas antes de chamar o Estágio 2 cortou `93,99%` das invocações sob *Fuzzing* (`493.771` → `29.665`), ao custo moderado de uma retransmissão abortada extra antes do resgate.
   * **Latência do Estágio 2 e janela de recuperação:** enquanto a latência simulada do Estágio 2 permanece abaixo do intervalo de retransmissão (`100–200 µs` vs. `260 µs`), a prevenção permanece praticamente invariável; ao ultrapassá-lo (`300 µs`), a Cache 1 absorve as retransmissões em voo com leve aumento nos descartes.

---

## 5. Limitações Identificadas na `v1.0`

A avaliação crítica da `v1.0` expôs com clareza seis fronteiras metodológicas e de engenharia:

1. **Cegueira temporal e ausência de defesa *anti-replay*:** ambos os estágios avaliam cada quadro de forma isolada (*stateless*), ignorando o intervalo entre chegadas e a evolução temporal dos sinais. A Cache 2 com `TTL = 100 ms` limita apenas memória e obsolescência do veredito — não impede ataques de *Replay*, negação de serviço ou *Spoofing* cujos valores permaneçam dentro da faixa normal (ex.: velocidade urbana válida no *Speedometer*).
2. **Semântica física idealizada no simulador inicial:** no simulador da `v1.0`, o Estágio 2 ainda tinha acesso aos 8 bytes de um quadro abortado no 5º byte (uma idealização de oráculo, já que no fio físico os bytes `D5..D7` são interrompidos pelo *Error Flag*), e a Cache 2 liberava prefixos sem auditar divergências no sufixo.
3. **Caches sem teto rígido e orquestração em Python:** embora os motores `iForest` fossem compilados em C nativo (`23,2–47,4 µs` médios no Estágio 1 em CPU *host*), o Coordenador e as caches rodavam em Python — sujeitos ao **GIL (*Global Interpreter Lock*)** e a estruturas dinâmicas sem capacidade fixa (atingindo `11.659` chaves sob *Fuzzing*).
4. **Particionamento embaralhado e seleção sob validação balanceada:** o embaralhamento global dos registros (herdado do protocolo *stateless* replicado) é incompatível com modelos temporais causais, e a seleção de hiperparâmetros por acurácia em validação `50%/50%` deixou falsos positivos residuais relevantes em teste desbalanceado.
5. ***Proxy* de ECU por `CAN ID` e restrição `DLC = 8`:** sem matriz **DBC (*Database CAN*)**, o simulador associou um contador `TEC` independente a cada identificador e filtrou quadros com menos de 8 bytes (`0,90%–2,29%` no *Car-Hacking*).
6. **Ausência de validação em hardware físico:** os tempos foram medidos em CPU x86 *host*, sem incluir sobrecarga de barramento **SPI (*Serial Peripheral Interface*)**, atrasos elétricos do transceptor, *jitter* de cauda nem transmissão física de *Error Frames*.

---

## 6. Ponte para a Evolução `v2.0`

Cada uma das limitações diagnosticadas na `v1.0` motivou diretamente a nova arquitetura do sistema (detalhada em [`docs/visao_geral_sistema.md`](../docs/visao_geral_sistema.md)):
* Substituição das caches dinâmicas em Python por **três tabelas de capacidade fixa em C11 *lock-free*** com auditoria pós-8º byte e prevenção de reincidência de sufixo;
* Adoção de **semântica física fiel do barramento CAN 2.0A** (sem acesso oracular aos bytes finais após aborto no 5º byte) e **particionamento estritamente cronológico** sem embaralhamento;
* Introdução de **decisão graduada em três zonas**, **invariante anti-travamento (*anti-latch-up*)**, **predição temporal intra-ID** e **consistência causal entre identificadores correlacionados**;
* Identificação formal da restrição física do controlador `MCP2515` (notificação apenas pós-EOF), reservando a captura bit a bit e a validação em bancada real à trilha de hardware **`v1.1`**.

---

### Mapa Rápido dos Artefatos da `v1.0`
* **Relatório técnico completo (PDF, 15 páginas):** [`relatorio/relatorio_can_ips.pdf`](relatorio/relatorio_can_ips.pdf)
* **Código-fonte da replicação e análise estatística:** [`run_experiments.py`](run_experiments.py), [`post_analysis.py`](post_analysis.py), [`utils.py`](utils.py), [`config.py`](config.py)
* **Prova de conceito em 3 *threads* e simulador `v1.0`:** [`poc_ips/`](poc_ips/) (motor em C `fast_iforest.c`, testes `test_equivalence.py` e `test_simulator.py`, resultados em `poc_ips/results/`)
* **Visão geral do sistema atual (`v2/`):** [`docs/visao_geral_sistema.md`](../docs/visao_geral_sistema.md)
* **Vitrine principal do repositório:** [`README.md`](../README.md)
