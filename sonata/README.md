# Notes from Annealing Experiments for the Sonata (`Flag`) Cycle

## “Dominant” vs. “Multilingual” Components

```bash
egrep -v 'agenttrove-0.0|common-pile-stackv2|dclm-1.0|dolmino-mix-100b-1125|hplt-4.0/megatron-lm/clean/eng_Latn|finemath-0.0|finephrase-0.0.0|finepdfs-1.0.0/megatron-lm/eng_Latn|finepdfs-edu-1.0.0/megatron-lm/eng_Latn|megamath-0.0.0|mixture-vitae-1.0|nemotron-cc-1.0|nemotron-mind-0.0|nemotron-pretraining-specialized-1|openwebmath-0.0.0|starcoder-0.0.0|swallow-code-2.0|swallow-math-2.0' ../../training/collection/flag/sonata/stable.txt | sed -e 's, , flag/,g' > multilingual0.txt

cat ../../training/collection/flag/sonata/stable.txt \
| while read line; do if grep "$line" multilingual0.txt > /dev/null; then true; else echo $line; fi; done | sed -e 's,agenttrove-0.0,agenttrove-0.0-pure,g' -e 's,dolmino-mix-100b-1125,dolmino-mix-100b-1125-pure,g' -e 's,finemath-0.0.0,finemath-0.0.0-pure,g' -e 's,megamath-0.0.0,megamath-0.0.0-pure,g' -e 's,openthoughts-3,openthoughts-3-pure,g' -e 's,openwebmath-0.0.0,openwebmath-0.0.0-pure,g' -e 's,starcoder-0.0.0,starcoder-0.0.0-pure,g' -e 's,swallow-code-2.0,swallow-code-2.0-pure,g' -e 's,swallow-math-2.0,swallow-math-2.0-pure,g' | sed 's, , flag/,g' > dominant0.txt
```

## Dominant Mixes (from Jenia), Adapted for Full Decontamination

```bash
for i in 1 2 3; do 
  sed -e 's,agenttrove-0.0,agenttrove-0.0-pure,g' -e 's,dolmino-mix-100b-1125,dolmino-mix-100b-1125-pure,g' -e 's,finemath-0.0.0,finemath-0.0.0-pure,g' -e 's,megamath-0.0.0,megamath-0.0.0-pure,g' -e 's,openthoughts-3,openthoughts-3-pure,g' -e 's,openwebmath-0.0.0,openwebmath-0.0.0-pure,g' -e 's,starcoder-0.0.0,starcoder-0.0.0-pure,g' -e 's,swallow-code-2.0,swallow-code-2.0-pure,g' -e 's,swallow-math-2.0,swallow-math-2.0-pure,g' ../prelude/dominant${i}.txt | sed -e 's,\(-pure/megatron-lm\)/\(.*\)_text_document,\1/openeurollm-256k/\2,g' > dominant${i}.txt;
done 
```

## Multilingual4: Only Clean HPLT & FinePDFs-Edu, Fill HPLT 4.0 by BSC-Edu Scores

```bash
grep -v nemotron-cc multilingual0.txt | sed -e 's,/noisy/,/clean/,g' -e 's,/finepdfs-1.0.0/,/finepdfs-edu-1.0.0/,g' > multilingual4.txt

./bsc-edu.py --calibrate $(echo .2/0.16307 | bc -l) multilingual4.txt > multilingual4b.txt
```


## Multilingual6: Only Clean HPLT & FinePDFs-Edu, Remove Multisynt/MT, Re-scale Linearly, Fill HPLT 4.0 by BSC-Edu Scores

```bash
grep -v nemotron-cc multilingual0.txt | sed -e 's,/noisy/,/clean/,g' -e 's,/finepdfs-1.0.0/,/finepdfs-edu-1.0.0/,g' > multilingual6.txt

./bsc-edu.py --calibrate $(echo .2/0.16307 | bc -l) multilingual6.txt > multilingual6b.txt

../create_mixture.py \
  --base /gpfs/projects/ehpc533/training-data-collection/ \
  --inputs ../prelude/dominant0bs.txt multilingual6b.txt \
  > datamix_mn5_sm6_d0.txt

../create_mixture.py \
  --base /gpfs/projects/ehpc533/training-data-collection/ \
  --inputs dominant1.txt multilingual6b.txt \
  > datamix_mn5_sm6_sd1.txt
```
