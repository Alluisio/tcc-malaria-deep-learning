# 🧬 Classificação Automatizada de Células Infectadas por Malária com Deep Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-GPU%20Notebooks-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/Licen%C3%A7a-MIT-green?style=for-the-badge)

> **Trabalho de Conclusão de Curso (TCC)** — Bacharelado em Engenharia de Software  
> **Instituição:** Centro Universitário Internacional UNINTER – Escola Superior Politécnica  
> **Autor:** Alluisio Machado da Silva  
> **Orientador:** Prof. Allan Christian Krainski Ferrari  

---

## 📌 Sobre o Projeto

Este repositório contém o código-fonte, o *pipeline* de pré-processamento, os experimentos comparativos e os gráficos gerados para o artigo científico:

> **"Estudo Comparativo de Arquiteturas de Aprendizado Profundo para Classificação Automatizada de Células Infectadas por Malária"**

O diagnóstico padrão-ouro da malária baseia-se na análise microscópica manual de esfregaços sanguíneos corados com Giemsa — um processo demorado e suscetível à fadiga visual e à variabilidade interobservador. Este estudo avalia empiricamente o compromisso (*trade-off*) entre **acurácia diagnóstica** (especialmente sensibilidade/*recall* para redução de falsos negativos) e **eficiência computacional** (latência de inferência e tamanho do modelo) de três arquiteturas de Redes Neurais Convolucionais (*Convolutional Neural Networks* – CNNs).

---

## 🧪 Arquiteturas Avaliadas

| Modelo | Paradigma | Características Principais | Foco da Análise |
| :--- | :--- | :--- | :--- |
| **Custom CNN** | Treinamento do zero (*from scratch*) | 4 blocos convolucionais (`3x3`), *Batch Normalization*, *Max Pooling*, *Dropout* (`0.3`) e saída *Sigmoid* | *Baseline* leve e customizado para o domínio celular |
| **MobileNetV2** | *Transfer Learning* (ImageNet) | Convoluções separáveis em profundidade (*Depthwise Separable Convolutions*) e resíduos invertidos | Baixa latência e viabilidade em hardware limitado/embarcado |
| **ResNet-50** | *Transfer Learning* (ImageNet) | Rede residual profunda com conexões de atalho (*Skip Connections*) | Referência de alta capacidade extrativa |

---

## 🗂️ Base de Dados

* **Dataset:** *Malaria Cell Images Dataset* — disponibilizado originalmente pelo *Lister Hill National Center for Biomedical Communications* (*National Institutes of Health* – NIH) e espelhado oficialmente no Kaggle.
* **Composição:** **27.558 imagens** de eritrócitos segmentados de esfregaços delgados, perfeitamente balanceadas:
  * **13.779** células parasitadas (`Parasitized` – *Plasmodium falciparum*)
  * **13.779** células saudáveis (`Uninfected`)
* **Particionamento Estratificado:** `70%` Treino (19.290) | `15%` Validação (4.134) | `15%` Teste Cego (4.134).
* **Pré-processamento:** Redimensionamento para `128x128` pixels, normalização `[0, 1]` e *data augmentation* no conjunto de treino (rotação ±20°, espelhamento horizontal/vertical e translação de 10%).

---

## 📁 Estrutura do Repositório

```text
tcc-malaria-deep-learning/
├── notebooks/
│   └── malaria_experiments_kaggle.ipynb   # Notebook autossuficiente pronto para execução no Kaggle GPU
├── src/
│   ├── __init__.py
│   ├── config.py                          # Hiperparâmetros e diretórios padronizados
│   ├── dataset.py                         # Validação de integridade, split estratificado e DataLoaders
│   ├── models.py                          # Definição da Custom CNN, MobileNetV2 e ResNet-50
│   ├── train.py                           # Loop de treinamento com Adam, BCE e Early Stopping
│   ├── evaluate.py                        # Métricas diagnósticas, curva ROC, matrizes e latência (ms)
│   └── run_all.py                         # Orquestrador completo do pipeline experimental
├── results/
│   ├── figures/                           # Gráficos em alta resolução (300 DPI) usados no artigo
│   └── metrics/                           # Tabelas comparativas em CSV/JSON geradas na simulação
├── requirements.txt                       # Dependências Python para reprodutibilidade
├── LICENSE
├── .gitignore
└── README.md
```

---

## 🚀 Como Reproduzir os Experimentos

### Opção 1: Kaggle Notebooks (Recomendado — GPU Gratuita)
1. Crie um novo Notebook no [Kaggle](https://www.kaggle.com/) e habilite em *Settings*:
   * **Accelerator:** `GPU T4 x2` ou `GPU P100`
   * **Internet:** `On` *(necessário para baixar os pesos pré-treinados ImageNet)*
2. Adicione o dataset oficial **Malaria Cell Images Dataset** (`iarunava/cell-images-for-detecting-malaria`) via *Add Input*.
3. Importe e execute o notebook `notebooks/malaria_experiments_kaggle.ipynb` (*Run All*).
4. Ao final, todas as métricas, matrizes de confusão e gráficos em 300 DPI serão empacotados em `/kaggle/working/tcc_resultados_kaggle.zip`.

### Opção 2: Execução Local (Python + GPU CUDA)
```bash
# 1. Clone o repositório
git clone https://github.com/Alluisio/tcc-malaria-deep-learning.git
cd tcc-malaria-deep-learning

# 2. Crie e ative o ambiente virtual
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Execute o pipeline completo (treino, teste cego, benchmark de latência e gráficos)
python -m src.run_all --data-dir caminho/para/cell_images
```

---

## 📊 Resultados Comparativos (Conjunto de Teste Cego — 4.134 imagens)

> **Ambiente experimental:** NVIDIA GeForce RTX 3070 Laptop GPU (8 GB VRAM), PyTorch `2.14.1+cu126`, CUDA `12.6`, Python `3.12.10` (`seed=42`, imagens `128x128`, *Early Stopping* com paciência = 5 épocas, latência medida em 1.000 iterações individuais com 50 *warmups*).

| Arquitetura | Acurácia | Sensibilidade (*Recall*) | Precisão | Especificidade | *F1-Score* | *AUC-ROC* | Falsos Negativos (FN) | Latência Média (ms/img) | Tamanho (MB) | Parâmetros |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN** | 96,13% | 95,55% | 96,67% | 96,71% | 96,11% | 0,9904 | 92 | **1,25 ± 0,27 ms** | **1,62 MB** | **421.921** |
| **MobileNetV2** | 96,57% | 95,94% | 97,16% | 97,19% | 96,54% | **0,9943** | 84 | 9,68 ± 2,19 ms | 8,73 MB | 2.225.153 |
| **ResNet-50** | **97,24%** | **96,76%** | **97,70%** | **97,73%** | **97,23%** | 0,9940 | **67** | 10,63 ± 1,38 ms | 89,99 MB | 23.510.081 |

### Principais Achados
* **Máxima Segurança Diagnóstica (`ResNet-50`):** obteve a maior acurácia (**97,24%**) e sensibilidade (**96,76%**), reduzindo os falsos negativos para apenas 67 em 2.067 células parasitadas, ao custo de ocupar **89,99 MB** (23,51 milhões de parâmetros).
* **Melhor Discriminação Global com Pegada Compacta (`MobileNetV2`):** atingiu a maior *AUC-ROC* (**0,9943**) e **96,57%** de acurácia ocupando apenas **8,73 MB** (10,3× menor que a ResNet-50) e convergindo em apenas **8 épocas**.
* **Máxima Velocidade e Leveza (`Custom CNN`):** com apenas **421.921 parâmetros (1,62 MB)**, superou **96,13%** de acurácia com latência de **1,25 ms/imagem** (**8,5× mais rápida** que a ResNet-50 em inferência unitária na GPU), mostrando-se altamente competitiva para sistemas embarcados ou ambientes com memória extremamente restrita.

<p align="center">
  <img src="results/figures/matrizes_confusao.png" alt="Matrizes de Confusão Comparativas" width="90%"/>
</p>
<p align="center">
  <img src="results/figures/tradeoff_eficiencia.png" alt="Trade-off F1-Score vs Latência e Tamanho" width="90%"/>
</p>

---

## 📚 Referências Principais

* **RAJARAMAN, S. et al.** *Pre-trained convolutional neural networks as feature extractors toward improved malaria parasite detection in thin blood smear images*. PeerJ, v. 6, e4568, 2018. DOI: [10.7717/peerj.4568](https://doi.org/10.7717/peerj.4568).
* **HE, K. et al.** *Deep residual learning for image recognition*. IEEE CVPR, 2016.
* **SANDLER, M. et al.** *MobileNetV2: Inverted residuals and linear bottlenecks*. IEEE CVPR, 2018.
* **POOSTCHI, M. et al.** *Image analysis and machine learning for detecting malaria*. Translational Research, v. 197, p. 36-55, 2018.

---

## 📄 Licença

Este projeto é distribuído para fins acadêmicos e científicos sob a licença **MIT**.
