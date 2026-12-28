# Experimentos

Acerto e macro-F1 em desenvolvimento: 260 regiões de uma só escrita, 6 volumes, `min_characters_to_try=10`.
O smoke foi medido com 50. "Sementes" lista cada treino, sem escolher o melhor.

| Id | Perfil | Escritas | Sementes | Acerto (%) | Macro-F1 |
|---|---|---|---|---|---|
| E0 | OSD original | 17 classes do Tesseract | – | 32,7 | 0,259 |
| E1 | `smoke` (mínimo 50) | 2 | 42 | 12,3 | 0,056 |
| E2 | `clean` | 7 | 42 | 67,7 | 0,619 |
| E3 | `historical` | 7 | 42 | 66,2 | 0,601 |
| E4 | `degraded` | 7 | 42 | 63,1 | 0,580 |
| E5 | `full` | 11 | 42, 43, 44 | 77,7 / 78,5 / 77,3 | 0,822 / 0,819 / 0,825 |
| – | `full` sem ruído e sem desgaste | 11 | 42 | 78,8 | 0,806 |
| – | `final`: `full` com desgaste e sem ruído do V3 | 11 | 42, 43, 44 | 82,7 / 83,5 / 84,2 | 0,868 / 0,881 / 0,887 |

E2 a E4 não têm copta, georgiano nem cirílico, por isso erram essas regiões por construção. Compare-os entre si.
Com uma semente cada, as diferenças entre eles (1,5 a 4,6 pontos) estão dentro do que a semente sozinha já causou:
uma configuração anterior de `full` variou de 73,1 a 81,5 em quatro sementes.

## O que não funcionou

- Dobrar as amostras por fonte e as páginas (`x-xl`): 73,5% e 0,775. O perfil foi retirado.
- Ruído de captura do V3: pior nas três sementes comparadas.
- Cirílico moderno: suas letras iguais às latinas tiravam acertos do latim.

## E6: `min_characters_to_try`

Feita com o E5, só em desenvolvimento. O valor é o mesmo nos dois modelos.

| Mínimo | Acerto E5 | F1 E5 | Acerto original | F1 original | Responde sem haver letras |
|---|---|---|---|---|---|
| 5 | 78,8 | 0,810 | 31,9 | 0,246 | 30/33 |
| 10 | 77,7 | 0,822 | 32,7 | 0,259 | 10/33 |
| 20 | 73,1 | 0,814 | 31,9 | 0,269 | 4/33 |
| 30 | 70,0 | 0,802 | 30,8 | 0,269 | 2/33 |
| 50 (padrão) | 58,1 | 0,720 | 25,0 | 0,240 | 0/33 |
| 100 | 31,5 | 0,443 | 17,7 | 0,210 | – |

Ficou 10. A varredura não foi repetida com o `final`.

## E7: letras reais

Mesmas 260 regiões de desenvolvimento, mínimo 10, sementes 42, 43 e 44. "Volume inédito" é validação cruzada em três
dobras: cada região é avaliada por um modelo que não viu letras daquele volume. "Página inédita" usa letras dos seis
volumes, mas nunca das páginas avaliadas; é mais otimista.

| Modelo | Acerto (%) | Macro-F1 | Sem o cirílico (de 237) |
|---|---|---|---|
| `final`, só sintético | 82,7 / 83,5 / 84,2 | 0,868 / 0,881 / 0,887 | 200 / 200 / 200 |
| `real`, volume inédito | 84,2 / 83,1 / 86,2 | 0,883 / 0,872 / 0,913 | 207 / 207 / 208 |
| `real`, página inédita | 86,9 / 86,9 / 86,9 | 0,920 / 0,921 / 0,923 | 206 / 206 / 206 |

O armênio sobe de 13–14 para 17 de 19. O cirílico só tem letras no PO025: com ele de fora cai para 9–16 de 23, e com
ele dentro vai a 20.

Uma escrita sem letras reais perde para as que têm:

- sem letras latinas reais, o latim cai para 40–41 de 68 (eram 50–52);
- em 150 blocos georgianos do PO019 fora do benchmark, o `real` acerta 39 a 49 e o `final`, 66 a 67.

Tirar as letras de PG e PL não muda o resultado (83,1%, uma semente).

### Ampliar os recortes não ajuda

Com o `final`, semente 42: 82,7% no tamanho original, 79,6% em 1,5x, 78,1% em 2x e 76,2% em 3x. As 21 regiões sem
resposta são quase todas linhas de 70 a 300 px, curtas demais para o OSD.

## E8: letras e vocabulário georgianos do PO019

55 páginas do PO019 fora do benchmark cederam 4.359 letras, e 64 cederam o vocabulário. Para avaliar, elas foram
divididas em duas metades, cada uma testada por um modelo que não viu suas letras.

| Medida | `final` | `real` com georgiano |
|---|---|---|
| 150 blocos georgianos em páginas inéditas | 66 | 148 |
| Desenvolvimento, sementes 42 / 43 / 44 (%) | 82,7 / 83,5 / 84,2 | 86,9 / 86,5 / 86,9 |
| Teste, semente 42 (%) | 80,6 | 90,6 |

É o modelo recomendado. O vocabulário inclui palavras das duas metades, o que pode favorecer um pouco a primeira linha.
