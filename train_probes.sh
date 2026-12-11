for layer in 9 18 27; do
  python probe_training.py \
    --input mixed.tls_sessions.json \
    --task c2 \
    --few-shot 10 \
    --model models/Qwen3-8B \
    --layer "$layer" \
    --pooling last \
    --max-packets 32 \
    --device cuda \
    --batch-size 2 \
    --split-by session \
    --test-size 0.20 \
    --seed 42 \
    --epochs 5 \
    --output-dir "probe_results/c2_layer_${layer}" || break
done
