# Revisão Bibliográfica Estruturada (Exploratória / *Scoping Review*): Sistemas de Prevenção de Intrusão (IPS) em Barramentos CAN Pós-2021

**Data do levantamento:** 09 de dezembro de 2026  
**Branch / Tag:** `main` (tag `v2.0`, originada na branch `v2-research`)  
**Artigo-semente (*Seed Paper*):** P. F. de Araujo-Filho, A. J. Pinheiro, G. Kaddoum, D. R. Campelo, and F. L. Soares, *"An Efficient Intrusion Prevention System for CAN: Hindering Cyber-Attacks With a Low-Cost Platform"*, **IEEE Access**, vol. 9, pp. 166855–166869, dez. 2021. DOI: `https://doi.org/10.1109/access.2021.3136147` (OpenAlex ID: `W4205625641`; **72 citações** registradas na base OpenAlex na data da consulta).

---

## 1. Protocolo de Busca, Critérios de Seleção e Limitações Metodológicas

Para fundamentar a extensão do projeto (`v2.0`) com rastreabilidade acadêmica, conduzimos uma **revisão bibliográfica estruturada de escopo (*scoping review* exploratória)** combinando **consultas reproduzíveis na base OpenAlex** (via `literature-search-openalex` CLI) e **verificação complementar via busca web e editoras** (para validação de autoria, *preprints* e metadados recentes). Não reivindicamos aqui uma revisão sistemática exaustiva no padrão PRISMA multi-bases.

### 1.1 Estratégias de Busca Executadas
1. **Bola de Neve Direta (*Forward Citation Snowballing*):** Recuperação integral de todos os trabalhos que citam o artigo-semente (`filter=cites:W4205625641`, `per-page=100`), totalizando **71 registros indexados** (2022–2026) na data da coleta (`2026-12-09`).
2. **Rastreamento dos Autores Originais:** Consulta às publicações pós-2021 de P. F. de Araujo-Filho (`filter=authorships.author.id:A5006927598,publication_year:>2021`) e D. R. de S. Campelo (`filter=authorships.author.id:A5078125093,publication_year:>2021`) para verificar se houve continuação direta da arquitetura de IPS ativo pré-EOF em CAN 2.0 pelo grupo original.
3. **Busca Direcionada em Título e Resumo (2022–2026):**
   * *Query A (CAN IPS):* `search="intrusion prevention" AND ("CAN bus" OR "Controller Area Network" OR "in-vehicle")`, `filter=publication_year:>2021` → 17 registros diretos.
   * *Query B (Error Frame / Bus-Off Defense):* `search=("error frame" OR "active error" OR "bus-off") AND ("Controller Area Network" OR "CAN bus") AND (intrusion OR prevention OR defense OR mitigation)`, `filter=publication_year:>2021` → 19 registros diretos.
4. **Verificação Direta por DOI e Consolidação:** Verificação direta de trabalhos temporais/correlacionais levantados em discussão prévia (`DriveShield`, `Koltai et al.`), deduplicação e seleção qualitativa dos **30 trabalhos listados integralmente na Seção 6**.

### 1.2 Critérios de Inclusão, Exclusão e Limitações de Cobertura
* **Incluídos:** Artigos publicados entre **2022 e 2026** em periódicos/conferências revisados por pares (IEEE, ACM, Springer, Elsevier, MDPI, SBC/JBCS) abordando: (i) IPS ativo/em linha para CAN; (ii) aceleração em hardware/controlador embarcado com restrições de tempo real; (iii) controle de risco de falsos positivos/disrupção e mitigação de *Bus-Off*; (iv) detecção temporal/furtiva em CAN; ou (v) *surveys* e estudos metodológicos sobre datasets e implantação real em CAN.
* **Excluídos:** Trabalhos fora do domínio automotivo/CAN (ex.: nuvem genérica, IoT sem barramento CAN, *ransomware*, fraude financeira) que citavam Araujo-Filho (2021) apenas de forma genérica, bem como duplicatas entre as *queries* (`W4205625641` citing set ∪ *Query A* ∪ *Query B*), resultando nos **30 trabalhos representativos** sintetizados nas Seções 2–6.
* **Limitações metodológicas declaradas:** (i) a recuperação primária baseou-se no índice do OpenAlex (que pode apresentar atraso de indexação ou variações de grafia/nome civil de autores, verificadas manualmente quando detectadas); e (ii) para artigos fechados atrás de *paywall* sem acesso institucional pela UFPE, a triagem e extração basearam-se em títulos, resumos estendidos e metadados públicos das editoras, enquanto textos completos acessíveis (como o artigo-semente de Araujo-Filho *et al.*, 2021, e o trabalho de Liu *et al.*, 2025) passaram por auditoria técnica integral.

---

## 2. O Que o Grupo Original Fez Após 2021?

A consulta aos trabalhos posteriores de Araujo-Filho e Campelo (2022–2026) demonstra que **o grupo não publicou uma continuação direta do IPS ativo pré-EOF com bytes parciais no barramento CAN clássico**. Suas linhas principais migraram para:
* **Automotive Ethernet / SOME/IP:** IDSs baseados em ML e *Deep Learning* multi-estágio e sequenciais (SBRC 2022 `10.5753/sbrc.2022.222153`, SBRC 2023 `10.5753/sbrc.2023.527`, *Ad Hoc Networks* 2024 `10.1016/j.adhoc.2024.103548`, *SeqWatch* SBRC 2025 `10.5753/sbrc.2025.5949`, *HIL-SOME/IP* 2026 `10.5281/zenodo.24754084`);
* **Redes 5G / Edge com GAN + TCN + Self-Attention:** *IEEE TNSM* 2023 (`10.1109/tnsm.2023.3260039`, 99 citações);
* **Ferramentas de simulação e ataques UDS:** *Yes, CARLA CAN* (SBRC Estendido 2026 `10.5753/sbrc_estendido.2026.23250`) e ataques de interrupção via UDS (ICVES 2025 `10.1109/icves65691.2025.11376345`).

Isso confirma que o problema específico de **aprimorar o IPS ativo pré-EOF de baixo custo sobre CAN 2.0 (sem alterar ECUs)** permanece em aberto na linha original.

---

## 3. Taxonomia do Estado da Arte Pós-2021 (2022–2026)

A análise dos artigos selecionados evidencia que a literatura evoluiu em **cinco frentes distintas**, com *trade-offs* bem claros em relação à proposta original de Araujo-Filho *et al.* (2021).

### 3.1 IPS Ativo Baseado em ML com Bloqueio por *Error Frame* (Evolução Direta)
Enquanto Araujo-Filho (2021) viabilizou o bloqueio pré-EOF (`< 86 µs`) em software (Raspberry Pi 4) cortando a entrada para os primeiros `N=5` bytes, a tendência dominante entre 2022 e 2026 para atingir tempo real foi **mover a inferência para dentro do silício (ASIC/FPGA acoplado ao controlador CAN)** — frequentemente usando modelos **supervisionados**:

* **Lee *et al.* (IEEE Access, 2025 — `10.1109/access.2025.3585956`):** Integra um *Random Forest* (baseado em comparações simples) diretamente a um controlador CAN em **ASIC (MPW)**, alcançando detecção média de **`1,86 µs`** e acurácia `>99%`, viabilizando bloqueio em tempo real do nó atacante. *Limitação:* exige silício ASIC dedicado e paradigma supervisionado.
* **Jang *et al.* (Electronics, 2026 — `10.3390/electronics15102108`):** Propõe CNN ultra-leve em *streaming* co-otimizada em hardware/software (síntese ASIC TSMC 28 nm, `70.592` portas, `2,02 mW`) integrada ao controlador CAN que gera **Error Frame** em tempo real. Adota pré-computação por ramos: **`11,46 µs`** no ramo de ID e **`5,68 µs`** após o fim do campo de dados (`>99,97%` em Car-Hacking para injeções conhecidas). *Limitação:* modelo supervisionado dependente de ASIC customizado e restrito à classificação em nível de **quadro individual** (detecção de injeção de mensagens sem modelar ordem temporal, frequência inter-quadros ou correlação entre múltiplos IDs).
* **Liu *et al.* (J-NANA, 2025 — `10.33969/j-nana.2025.050101`, cita Araujo-Filho 2021; texto integral analisado):** Propõe um método estatístico não supervisionado sobre uma matriz binária `8×8` do payload (somas de linha `P_x` e coluna `Q_y`, razões `B_x = P_x / Q_x` e 28 razões triangulares `Z_ij = B_i / B_j`, com 4 features selecionadas por IQR por `CAN ID`), embarcado em **STM32F407ZGT6/MINI** + transceptor `TJA1050`.
  * *Esclarecimento arquitetural crucial (após leitura integral):* **Não realiza bloqueio ativo no barramento via *Error Frame***. A validação roda no tempo ocioso da própria ECU receptora **após o armazenamento do quadro completo na *receive mailbox*** (apenas impedindo a execução interna naquela ECU). Assim, apesar de alegar "não modificar a arquitetura da ECU", exige alterar o firmware de toda ECU receptora — e outras ECUs sem esse firmware continuam recebendo o ataque no barramento.
  * *Orçamento temporal real:* Os **`64 µs`** obtidos após otimização em aritmética inteira/*bit-shift* (reduzindo `~9×` frente aos `0,58 ms` iniciais em *float*, com pegada total de apenas `4,28 KB`: `3,03 KB` de código + `1,28 KB` de parâmetros em *structs* para 10 IDs) atendem à chegada do próximo quadro na *mailbox* (`108 bits × 2 µs = 216 µs`, erroneamente grafado como `"2 ms"`/`"216 ms"` no artigo), mas **não** cabem na janela de `38 µs` pós-8º byte para injeção de *Error Frame* pré-EOF a `500 kbps`.
  * *Fragilidades técnicas identificadas:* (i) risco de **divisão por zero** não tratado em `P_x / Q_x` e `B_i / B_j` quando bytes/colunas são nulos (comum em CAN); (ii) colisões de *popcount* (permutações de bits que preservam somas de linha/coluna são invisíveis); (iii) garantia artificial de **`0%` FP** obtida esticando limiares IQR (`k = 1,5..7,0`, percentis `10%–90%`, com confusão terminológica repetida no pseudo-código escrevendo `"0% false negative rate"`); (iv) avaliação restrita a apenas **10 IDs** (8 do OTIDS + 2 do Car-Hacking, com typo `0x361` para `0x316`); e (v) cegueira completa a ataques temporais (*DoS*, *Replay*, *Spoofing in-range*). Ainda assim, traz lições valiosas de engenharia: **aritmética inteira/*bit-shift***, *structs* compactas em C, filtragem prévia por `CAN ID` e cenários de *tampering* controlado de 3–10 bits (`OTIDS-X`/`Car-hacking-X`).
* **SecCAN (Khandelwal & Shreejith, IEEE ESL, 2025 — `10.1109/les.2025.3572858`, cita Araujo-Filho 2021) e CAN't Be Hacked (Im *et al.*, FPT, 2025 — `10.1109/icfpt67023.2025.00015`, cita Araujo-Filho 2021):** Embutem o acelerador ML (rede quantizada ou árvore de decisão) diretamente no *datapath* de recepção do controlador CAN em **FPGA**, ocultando a latência dentro da própria janela de recepção do quadro (`73,7 µJ/msg` no `SecCAN`; speedup de `70,5×` no `CAN't Be Hacked`), ainda focados primariamente na etapa de detecção (*IDS*) e exigindo FPGA/controlador estendido.

### 3.2 IPS Determinístico, Protocolar e de Camada Física (Sem ML Probabilístico)
Para fugir da imprevisibilidade de falsos positivos do ML ao injetar *Error Frames*, uma forte vertente optou por **defesas determinísticas ou na camada física/protocolar**:

* **Jichici *et al.* (IEEE T-ITS, 2022 — `10.1109/tits.2022.3151712`, 41 citações):** IPS determinístico para caminhões **SAE J1939** que elimina quadros manipulados em tempo real sobrescrevendo-os com **Error Flags** em controladores automotivos. *Limitação:* depende de conhecimento *caixa-branca* completo da especificação J1939 (inaplicável a carros de passeio com DBC proprietário).
* **CANTXSec (Donadel *et al.*, ACNS / LNCS, 2025 — `10.1007/978-3-031-95764-2_17`, cita Araujo-Filho 2021):** IDPS determinístico que monitora os sinais físicos de ativação dos pinos TX das ECUs para validar a origem de cada quadro no barramento (`100%` de detecção para ataques de injeção de quadro e de bit único; `100%` de prevenção de injeção de quadros em bancada MCU). *Limitação:* exige intervenção física/cabeamento para monitorar o pino TX de cada ECU.
* **MichiCAN (Pesé *et al.*, IEEE/IFIP DSN, 2025 — `10.1109/dsn64029.2025.00050`):** Defesa distribuída retrocompatível que utiliza acesso em nível de bit de controladores CAN integrados em MCUs modernos para detectar ataques DoS e *spoofing* já na **fase de arbitragem** e forçar a ECU atacante ao estado **Bus-Off** (validado em protótipo e veículo real).
* **Song *et al.* (Electronics, 2026 — `10.3390/electronics15081695`):** Propõe um **6º tipo de erro no protocolo CAN (ISO 11898)** dedicado à cibersegurança (validado em FPGA e Vector CANoe) para diferenciar ruído elétrico de ataques de *impersonation* e *replay* e invalidar quadros maliciosos. *Limitação:* exige alteração do padrão ISO 11898.
* **Bitrate Hopping (Lambert *et al.*, ISPDC, 2025 — `10.1109/ispdc67428.2025.00027`):** Prevenção por salto pseudoaleatório sincronizado da taxa de bits entre ECUs confiáveis. *Limitação:* exige modificação e sincronização de todas as ECUs da rede.
* **Saini & Islam (Electronics, 2024 — `10.3390/electronics13132672`):** Protótipo FPGA reconfigurável focado em detectar e responder a **ataques de Bus-Off** (`BOAD111`: detecção em `3,25 ms`).

### 3.3 Controle de Risco de Falsos Positivos, Resposta Graduada e Arquiteturas em Múltiplos Estágios
Esta frente conversa **diretamente** com nossa arquitetura `Dual-Cache` (`v1.0`) e com a proposta de **3 Zonas / Escore Contínuo** do `Eixo 1`:

* **ARGUS (Khan *et al.*, IEEE IoT Journal, 2026 — `10.1109/jiot.2026.3732757`):** *Budgeted Vehicular Intrusion Prevention via Calibrated Uncertainty and Conformal Risk Control*. Artigo de destaque que formaliza exatamente o dilema de segurança vs. disponibilidade em IPS veicular: toda ação ativa de bloqueio por falso positivo gera custo de disrupção física. Combina um *Sequence Transformer* quantizado (INT8) com **controle de risco conformal (*Split-Conformal Neyman-Pearson*)** que mapeia um escore calibrado `σ(E) ∈ [0, 1]` para uma **escada de 6 níveis de resposta**, garantindo teto estatístico livre de distribuição (`α = 0,01`) na taxa de disrupção benigna (AUROC `0,9998` no ROAD e `0,9981` no CIC-IoV2024).
  * *Limitações explícitas do próprio ARGUS:* (i) latência de **`~0,80 ms` por janela** em CPU *host* Apple M-series (~10× acima da janela pré-EOF de `86 µs`); (ii) **não** executa em barramento CAN físico nem modela confinamento de erros CAN 2.0A (`TEC`, `Error Passive`, recuperação de `Bus-Off`).
* **Im, Lee & Lee (Sensors, 2024 — `10.3390/s24092807`, cita Araujo-Filho 2021):** Combina classificadores ML leves com **filtros de verificação cruzada (*cross-check filters*)** sobre ID e payload para elevar a acurácia (`>99%`), atuando como IDS sem mecanismo de bloqueio pré-EOF ou mitigação de *Bus-Off*.
* **LIDS (Yu *et al.*, IEEE TCAD, 2025 — `10.1109/tcad.2025.3543431`, cita Araujo-Filho 2021):** Arquitetura em dois estágios (*list screening* para DoS/Fuzzing → MLP para *Impersonation*) operando em hardware restrito (`520 KB` RAM / `240 MHz`), porém focada em detecção (IDS).
* **Al Shojaa *et al.* (eSmarTA, 2026 — `10.1109/esmarta70636.2026.11652125`):** Avalia decisões *allow/block* com árvores de decisão (`Random Forest` `99,6%` em Car-Hacking), mas trata a prevenção apenas como camada de decisão em software sem modelar o barramento CAN.

### 3.4 Detecção Temporal e Ataques Furtivos (*Stealthy* / *Masquerade*)
Os avanços contra ataques que preservam valores individualmente válidos (o foco futuro do nosso `Eixo 2`) concentram-se quase integralmente em **IDSs baseados em janelas** ou **FPGAs**, ainda longe do bloqueio pré-EOF em software de baixo custo:

* **DriveShield (Jia *et al.*, JKSU-CIS, 2025 — `10.1007/s44443-025-00273-2`):** Funde intervalos temporais granulares com valores de sinais físicos em um *Adversarial Autoencoder* não supervisionado para ataques furtivos (*masquerade*). Eficaz em detecção, mas com custo computacional incompatível com bloqueio pré-EOF em linha.
* **Koltai, Gazdag & Ács (ICISSP, 2024 — `10.5220/0012360400003648`):** Integra previsão de séries temporais e correlação entre múltiplos sinais físicos para capturar desvios sutis *in-range*, operando como IDS pós-recepção.
* **Deep Defence on Wheels (Khandelwal & Shreejith, ACM TECS, 2026 — `10.1145/3858340`, cita Araujo-Filho 2021):** Arquitetura dual em **FPGA (ZCU104)** unindo `QLSTM-IDS` supervisionado (`0,25 ms`, `>99,9%`) e `QCAE-IDS` não supervisionado (`0,42 ms`, autoencoder convolucional quantizado sobre sequências de CAN-ID, `>99%`, evolução de ASAP 2023 `10.1109/asap57973.2023.00033`). Mesmo em FPGA, opera em janela na escala de `0,25–0,42 ms` (IDS, não bloqueio pré-EOF de `86 µs`).
* **MR-TCN (Hellemans *et al.*, IEEE T-ITS, 2025 — `10.1109/tits.2025.3590301`, cita Araujo-Filho 2021):** Rede convolucional temporal reduzida acelerada em FPGA para CAN CC, CAN FD e Automotive Ethernet.
* **CC-IDPS (Li *et al.*, IEEE TCCN, 2024 — `10.1109/tccn.2024.3516052`, cita Araujo-Filho 2021):** IDPS colaborativo com janela deslizante, BERT e nuvem — inviável para bloqueio autônomo pré-EOF.

### 3.5 *Surveys* Recentes e Críticas Metodológicas a Datasets (2023–2026)
* **El-Fatyany *et al.* (IEEE COMST, 2026 — `10.1109/comst.2026.3674515`, cita Araujo-Filho 2021):** *Survey* 2020–2025 de IDS e IPS intra/inter-veicular; destaca a escassez de IPSs práticos frente à abundância de IDSs.
* **Ghadi & Mohd (JBCS, 2026 — `10.5753/jbcs.2026.6140`, cita Araujo-Filho 2021):** *Survey* 2019–2025 focado em implantação real; critica explicitamente trabalhos que alegam ser *"lightweight"* ou *"real-time"* sem evidência embarcada ou análise rigorosa de tempo de execução.
* **can-sleuth (B. Kidmose, A. B. Kidmose & W. Meng, IJIS, 2025 — `10.1007/s10207-025-01038-8`):** *(Nota: B. Kidmose publicou revisões anteriores como B. Lampe, grafia que ainda aparece em registros do OpenAlex.)* Compara 6 datasets automotivos (`HCRL Car-Hacking`, `HCRL Survival`, `ROAD`, `UNIMORE Bus-Off/DAGA/Ventus`) contra 16 IDSs e demonstra que o `Car-Hacking` sozinho tem poder discriminativo menor e esconde *overfitting* a um único veículo, enquanto datasets mais modernos (com ataques furtivos/masquerade e separação rigorosa) diferenciam muito melhor os modelos.
* **Lampe & Meng (IEEE COMST, 2023 — `10.1109/comst.2023.3309864`, cita Araujo-Filho 2021)** e **Wang *et al.* (IEEE Network, 2024 — `10.1109/mnet.2024.3486220`):** Revisões estruturais sobre desafios de implantação em redes CAN.

---

## 4. Tabela Comparativa Sintética (Artigo-Semente vs. Fronteira 2022–2026)

| Trabalho (Ano) | Tipo | Paradigma / Modelo | Mecanismo Ativo (IPS)? | Temporal / Furtivo? | Plataforma & Latência Reportada | Modifica ECU / Protocolo? | Trato de FP / Bus-Off do IPS? |
| :--- | :---: | :--- | :--- | :---: | :--- | :---: | :---: |
| **Araujo-Filho *et al.*** (2021) *(Base)* | IPS | Não sup. (`iForest_5F`) | Sim (*Error Frame* pré-EOF, 5B) | Não | RPi 4 + MCP2515 (`~78,5 µs`) | Não | Não |
| **Jichici *et al.*** (2022) | IPS | Determinístico (SAE J1939) | Sim (*Error Flag* em linha) | Sim (regras J1939) | Controladores automotivos | Não (mas exige J1939) | Não (determinístico) |
| **Liu *et al.*** (2025) *(lido na íntegra)* | IPS (ECU) | Não sup. (razões matriz `8×8` + IQR) | Não no fio (descarte na *receive mailbox* pós-EOF) | Não | STM32F407 (`64 µs` int; `4,28 KB`) | Sim (firmware de cada ECU receptora) | Força `0%` FP esticando IQR (frágil) |
| **Lee *et al.*** (2025) | IPS | Supervisionado (*Random Forest*) | Sim (integrado ao controlador) | Não | **ASIC** MPW (`1,86 µs`) | Sim (novo controlador) | Não |
| **Jang *et al.*** (2026) | IPS | Supervisionado (CNN *streaming*) | Sim (*Error Frame* pré-EOF) | Não (quadro individual) | **ASIC 28 nm** (`11,46 + 5,68 µs`) | Sim (novo controlador) | Não |
| **CANTXSec** (2025) | IDPS | Determinístico (ativação TX) | Sim (FIAs `100%`) | Sim (origem física) | MCU (STM32/Arduino) | Sim (pinos TX físicos) | Determinístico |
| **MichiCAN** (2025) | IPS | Determinístico (*bit-level*) | Sim (*Bus-Off* no atacante) | Parcial (DoS/arbitr.) | MCU integrado (veículo real) | Sim (FW/MCU integrado) | Sim (foco DoS/Spoof) |
| **Song *et al.*** (2026) | IPS | Protocolar (6º tipo de erro) | Sim (*Cybersecurity Error Frame*) | Sim (*impersonation/replay*) | FPGA / CANoe | Sim (altera ISO 11898) | Diferencia ruído/ataque |
| **SecCAN** (2025) / **Deep Defence** (2026) | IDS | Quantizado (`QLSTM` + `QCAE`) | Não (IDS no *datapath*/FPGA) | Sim (sequência IDs) | **FPGA** ZCU104 (`0,25–0,42 ms`) | Sim (controlador/FPGA) | N/A (passivo) |
| **DriveShield** (2025) / **Koltai** (2024) | IDS | Não sup. (AAE / previsão+corr.) | Não (IDS passivo) | **Sim** (ataques furtivos) | CPU/GPU (escala ms–s) | Não | N/A (passivo) |
| **ARGUS** (2026) | IPS | Seq. Transformer + *Conformal* | Simulado (escada 6 níveis) | **Sim** (janelas seq.) | Host Apple M (`~0,80 ms`/janela) | Não (em simulação) | **Sim** (*budget* α, mas sem TEC/Bus-Off) |
| **Nosso Projeto (`v1.0`)** | IPS (PoC) | Não sup. (`iForest_5F` → `ID+8B`) | Simulado (*Error Flag* + *Dual-Cache*) | Não (próxima etapa) | C + Python *host* (`23–47 µs` E1) | Não | **Sim** (simulador CAN 2.0A `TEC`/Bus-Off) |
| **Nosso Projeto (`v2.0`)** | IPS (PoC) | Não sup. (`iForest_5F` quant.) + `AR(k=4)` intra-ID + Atenção *Cross-ID* (opc.) | Simulado (Modos A/B + 3 caches pré-EOF `D4`/`D7`) | **Sim** (cadência `Δt`, intra-ID e *Cross-ID* causal) | Núcleos C11 + sim. Python (`P99` `5,8–15,1 µs` L0; `367 ns–2,15 µs` L3 Fase A; `< 480 KiB` RT) | Não (requer captura/injeção em bit na `v1.1`) | **Sim** (3 zonas, anti-*latch-up*, `TEC`/Bus-Off, `FFE` e `Disr1st`) |

---

## 5. Posicionamento Científico e Oportunidade na Interseção do Levantamento

Em vez de reivindicar lacunas absolutas ou provar ausência universal em toda a literatura — o que exigiria uma revisão sistemática multi-bases completa —, o conjunto de 30 estudos examinados neste levantamento exploratório (2022–2026) sugere que a contribuição mais defensável da `v2.0` reside na **interseção simultânea de quatro propriedades que aparecem dissociadas nos trabalhos analisados**:

1. **Restrição Física de IPS Ativo Pré-EOF sem Modificar ECUs Existentes:**
   Entre os trabalhos analisados que efetivamente interrompem o quadro malicioso antes do `EOF`, a maioria recorre a **controladores customizados em ASIC/FPGA** com modelos supervisionados (Lee 2025, Jang 2026) ou a **intervenções físicas/protocolares** nas ECUs (`CANTXSec`, `MichiCAN`, 6º tipo de erro ISO 11898, `Bitrate Hopping`). Soluções econômicas em MCU padrão, como Liu *et al.* (2025, `STM32F407`), validam apenas na *receive mailbox* pós-EOF (`64 µs` após o quadro completo, exigindo firmware em cada ECU receptora). Permanece pouco explorado o espaço de um **nó IPS autônomo de baixo custo**, acoplado ao barramento sem DBC proprietário e sem alterar as ECUs originais (exigindo apenas interface de captura/atuação em nível de bit, como PIO/MCU/CPLD, para superar a limitação pós-EOF de controladores SPI como o `MCP2515`).
2. **Contexto Temporal Causal compatível com o Orçamento de Decisão Pré-EOF:**
   Nos estudos revisados, os detectores capazes de capturar ataques furtivos *in-range* e *masquerade* (`DriveShield`, `Koltai`, `QLSTM/QCAE` em FPGA, `ARGUS`, `MR-TCN`) operam sobre janelas completas com latências entre `0,25 ms` e dezenas de milissegundos — atuando como IDSs ou políticas pós-janela, fora do orçamento sub-`86 µs` pré-EOF. Projetar representações temporais **estritamente causais e pré-computáveis** que informem a decisão rápida sem violar esse orçamento de cauda constitui uma questão técnica aberta e bem delimitada.
3. **Resposta Graduada com Controle Empírico/Adaptativo de Disrupção Benigna:**
   O `ARGUS` (IEEE IoT J., 2026) estabeleceu um marco importante ao tratar a prevenção veicular sob um orçamento explícito `α` de disrupção benigna, porém opera na escala de `~0,80 ms` por janela e assume garantias *split-conformal* sem acoplamento ao protocolo físico. Adaptar a ideia de **decisão graduada calibrada (3 zonas + verificação assíncrona em segundo estágio)** ao regime estritamente causal e não-permutável de quadros CAN em trânsito conecta diretamente a linha de `Araujo-Filho (2021)` à formulação de risco de `ARGUS (2026)`.
4. **Avaliação Sistêmica do Confinamento de Erros CAN 2.0A (`TEC` / `Error Passive` / `Bus-Off`) sob Splits Cronológicos:**
   Nem os IPSs em ASIC/FPGA revisados nem frameworks de controle de risco como o `ARGUS` quantificam como falsos positivos residuais e políticas de cache interagem com os contadores nativos de erro do padrão CAN 2.0A (`TEC += 8` por *Active Error Flag* até `Error Passive` e `Bus-Off`). Combinar essa modelagem sistêmica do barramento com **particionamento estritamente cronológico sem vazamento** e datasets com ataques temporais/furtivos reais (`OpelAstra`/`RenaultClio` e, futuramente, `ROAD`, atendendo às recomendações de `can-sleuth` 2025 e `Ghadi & Mohd` 2026) confere rigor experimental diferenciado ao projeto.

---

## 6. Referências Bibliográficas e Fontes Consultadas

> **Nota sobre fontes e licenças:** Os metadados bibliográficos e resumos desta revisão foram obtidos via **OpenAlex** (`literature-search-openalex`; consulte os termos de uso em `https://help.openalex.org/`) com verificação complementar via busca web. Antes de redistribuir ou reutilizar integralmente qualquer artigo listado abaixo, verifique a licença específica de cada publicação junto à editora correspondente.

1. P. F. de Araujo-Filho *et al.*, "An Efficient Intrusion Prevention System for CAN: Hindering Cyber-Attacks With a Low-Cost Platform," *IEEE Access*, 2021. https://doi.org/10.1109/access.2021.3136147
2. A. El-Fatyany *et al.*, "Intrusion Detection and Prevention for Intra- and Inter-Vehicle Networks: A Comprehensive Survey," *IEEE Communications Surveys & Tutorials*, 2026. https://doi.org/10.1109/comst.2026.3674515
3. M. H. Khan *et al.*, "ARGUS: Budgeted Vehicular Intrusion Prevention via Calibrated Uncertainty and Conformal Risk Control," *IEEE Internet of Things Journal*, 2026. https://doi.org/10.1109/jiot.2026.3732757
4. Y. Jang *et al.*, "Hardware–Software Co-Optimized Lightweight Real-Time CAN Intrusion Detection and Prevention System for ECUs," *Electronics*, 2026. https://doi.org/10.3390/electronics15102108
5. Y. Song *et al.*, "Proposal for the Sixth Error Type for Cyberattack Detection and Defense in CAN Protocol," *Electronics*, 2026. https://doi.org/10.3390/electronics15081695
6. S. Khandelwal and S. Shreejith, "Deep Defence on Wheels: A Dual Intrusion Detection System Architecture for Comprehensive In-Vehicle Network Security," *ACM Trans. Embedded Computing Systems*, 2026. https://doi.org/10.1145/3858340
7. A. Ghadi and T. K. Mohd, "Learning-Based Intrusion Detection Systems for In-Vehicle CAN Networks: A Comprehensive Survey with Deployment and Real-Time Considerations," *Journal of the Brazilian Computer Society*, 2026. https://doi.org/10.5753/jbcs.2026.6140
8. Y. A. M. N. Al Shojaa *et al.*, "A Progressive Machine Learning Framework for Intrusion Prevention in Controller Area Networks," *eSmarTA*, 2026. https://doi.org/10.1109/esmarta70636.2026.11652125
9. J. Lee *et al.*, "ASIC Design for Real-Time CAN-Bus Intrusion Detection and Prevention System Using Random Forest," *IEEE Access*, 2025. https://doi.org/10.1109/access.2025.3585956
10. D. Donadel *et al.*, "CANTXSec: A Deterministic Intrusion Detection and Prevention System for CAN Bus Monitoring ECU Activations," *ACNS / LNCS*, 2025. https://doi.org/10.1007/978-3-031-95764-2_17
11. M. D. Pesé *et al.*, "MichiCAN: Spoofing and Denial-of-Service Protection using Integrated CAN Controllers," *IEEE/IFIP DSN*, 2025. https://doi.org/10.1109/dsn64029.2025.00050
12. S. Khandelwal and S. Shreejith, "SecCAN: An Extended CAN Controller With Embedded Intrusion Detection," *IEEE Embedded Systems Letters*, 2025. https://doi.org/10.1109/les.2025.3572858
13. Z. Liu *et al.*, "Intrusion Prevention System Against Spoofed Data Frames at the Electronic Control Unit Level," *J. Networking and Network Applications*, 2025. https://doi.org/10.33969/j-nana.2025.050101
14. H. Im *et al.*, "CAN't Be Hacked: A Decision Tree-Based Intrusion Detection System for CAN Security," *IEEE FPT*, 2025. https://doi.org/10.1109/icfpt67023.2025.00015
15. W. L. Lambert *et al.*, "Bitrate Hopping: An Intrusion Prevention Technique to Secure the CAN Bus-Based Distributed Network," *ISPDC*, 2025. https://doi.org/10.1109/ispdc67428.2025.00027
16. W. Hellemans *et al.*, "Toward a Real-Time Intrusion Detection System for Modern In-Vehicle Networks," *IEEE Trans. Intelligent Transportation Systems*, 2025. https://doi.org/10.1109/tits.2025.3590301
17. Z. Yu *et al.*, "LIDS: A Lightweight Intrusion Detection System for Controller Area Network," *IEEE Trans. Computer-Aided Design of Integrated Circuits and Systems*, 2025. https://doi.org/10.1109/tcad.2025.3543431
18. H. Jia *et al.*, "Driveshield: Unmasking stealthy attacks on CAN bus via adversarial spatiotemporal feature learning," *J. King Saud Univ. - Comput. Inf. Sci.*, 2025. https://doi.org/10.1007/s44443-025-00273-2
19. B. Kidmose (née Lampe), A. B. Kidmose, and W. Meng, "can-sleuth: Sleuthing out the capabilities, limitations, and performance impacts of automotive intrusion detection datasets," *Int. J. Information Security*, vol. 24, art. 193, 2025. https://doi.org/10.1007/s10207-025-01038-8
20. H. Im, D. Lee, and S. Lee, "A Novel Architecture for an Intrusion Detection System Utilizing Cross-Check Filters for In-Vehicle Networks," *Sensors*, 2024. https://doi.org/10.3390/s24092807
21. S. Li *et al.*, "A Cloud Collaborative-Based Intrusion Detection and Prevention System for IVN," *IEEE Trans. Cognitive Communications and Networking*, 2024. https://doi.org/10.1109/tccn.2024.3516052
22. R. Saini and R. Islam, "Reconfigurable CAN Intrusion Detection and Response System," *Electronics*, 2024. https://doi.org/10.3390/electronics13132672
23. B. Koltai, A. Gazdag, and G. Ács, "Supporting CAN Bus Anomaly Detection with Correlation Data," *ICISSP*, 2024. https://doi.org/10.5220/0012360400003648
24. L. Wang *et al.*, "Deploying Intrusion Detection on In-Vehicle Networks: Challenges and Opportunities," *IEEE Network*, 2024. https://doi.org/10.1109/mnet.2024.3486220
25. B. Lampe and W. Meng, "Intrusion Detection in the Automotive Domain: A Comprehensive Review," *IEEE Communications Surveys & Tutorials*, 2023. https://doi.org/10.1109/comst.2023.3309864
26. S. Khandelwal and S. Shreejith, "Real-Time Zero-Day Intrusion Detection System for Automotive Controller Area Network on FPGAs," *IEEE ASAP*, 2023. https://doi.org/10.1109/asap57973.2023.00033
27. P. F. de Araujo-Filho *et al.*, "Unsupervised GAN-Based Intrusion Detection System Using Temporal Convolutional Networks and Self-Attention," *IEEE TNSM*, 2023. https://doi.org/10.1109/tnsm.2023.3260039
28. C. Jichici *et al.*, "Effective Intrusion Detection and Prevention for the Commercial Vehicle SAE J1939 CAN Bus," *IEEE Trans. Intelligent Transportation Systems*, 2022. https://doi.org/10.1109/tits.2022.3151712
29. S. Khandelwal and S. Shreejith, "A Lightweight FPGA-based IDS-ECU Architecture for Automotive CAN," *IEEE FPT*, 2022. https://doi.org/10.1109/icfpt56656.2022.9974508
30. S. Khandelwal and S. Shreejith, "A Lightweight Multi-Attack CAN Intrusion Detection System on Hybrid FPGAs," *IEEE FPL*, 2022. https://doi.org/10.1109/fpl57034.2022.00070
