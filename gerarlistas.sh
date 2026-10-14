#!/bin/bash
# data/migne-ground-truth_chunks
# data/migne-ground-truth

# data/migne-ground-truth data/migne-ground-truth_chunks
## find data/migne-ground-truth.old data/migne-ground-truth_chunks_1 data/migne-ground-truth_chunks_2 data/migne-ground-truth_chunks -name "*.lstmf" | sort | shuf > all-lstmf



# LISTAS=$(find data/migne-ground-truth.old -name "*.lstmf" | shuf | head -n 500000)

find  data/migne-ground-truth_chunks -name "*.lstmf" > all-lstmf
# cat /homessddata/Projects/pdfocr/training_bundles/all.list >> all-lstmf

# cat /homessddata/Projects/pdfocr/training_bundles/all.list > all-lstmf
# TOTAL=$(wc -l < all-lstmf)
# PROPORCAO=$(( TOTAL * 100 / 100 ))
# # | head -n "$PROPORCAO"
# find  data/migne-ground-truth_chunks -name "*.lstmf"  | shuf >> all-lstmf

# find data/migne-ground-truth.old -name "*.lstmf" | sort | shuf > all-lstmf

# Supersample da lista sintética repetindo o arquivo
# for i in {1..80}
# do
#     echo "$ALL_LISTAS" >> all-lstmf
# done

# echo "$LISTAS" >> all-lstmf
sort all-lstmf | shuf | sponge all-lstmf


# find  data/migne-ground-truth_chunks -name "*.lstmf" | sort | shuf > all-lstmf
TOTAL=$(wc -l < all-lstmf)
TRAIN=$(( TOTAL * 90 / 100 ))

head -n "$TRAIN" all-lstmf > list.train
tail -n +"$((TRAIN + 1))" all-lstmf > list.eval

echo "Treino: $(wc -l < list.train)"
echo "Avaliação: $(wc -l < list.eval)"

