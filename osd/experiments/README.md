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
