import pandas as pd
from pathlib import Path

def analyze_errors(df_results, out_csv, out_md):
    """
    df_results should contain columns:
    tweet_id, true_label, text_pred, image_pred, multi_pred
    """
    
    # 1. Text-only correct / image-only wrong
    mask_text_c_img_w = (df_results['true_label'] == df_results['text_pred']) & (df_results['true_label'] != df_results['image_pred'])
    count_1 = mask_text_c_img_w.sum()
    
    # 2. Image-only correct / text-only wrong
    mask_img_c_text_w = (df_results['true_label'] == df_results['image_pred']) & (df_results['true_label'] != df_results['text_pred'])
    count_2 = mask_img_c_text_w.sum()
    
    # 3. Both wrong
    mask_both_w = (df_results['true_label'] != df_results['image_pred']) & (df_results['true_label'] != df_results['text_pred'])
    count_3 = mask_both_w.sum()
    
    # 4. Multimodal correct while both single modalities are wrong
    mask_multi_c_both_w = mask_both_w & (df_results['true_label'] == df_results['multi_pred'])
    count_4 = mask_multi_c_both_w.sum()
    
    # 5. Multimodal wrong while one single modality was correct
    mask_one_c = ((df_results['true_label'] == df_results['text_pred']) | (df_results['true_label'] == df_results['image_pred']))
    mask_multi_w_one_c = mask_one_c & (df_results['true_label'] != df_results['multi_pred'])
    count_5 = mask_multi_w_one_c.sum()
    
    # 6. How often fusion resolves ambiguous cases vs hurts
    fusion_helps = count_4
    fusion_hurts = mask_multi_w_one_c.sum()
    
    summary_md = f"""# Phase 10 Error Analysis & Modality Contribution

## Modality Complementarity
- **Text-only correct, Image-only wrong**: {count_1}
- **Image-only correct, Text-only wrong**: {count_2}
- **Both single modalities wrong**: {count_3}

## Fusion Effectiveness
- **Synergy**: Multimodal correct while BOTH single modalities were wrong: **{count_4}**
- **Destructive Interference**: Multimodal wrong while AT LEAST ONE single modality was correct: **{count_5}**

## Conclusion
- Image improves text prediction (Image correct, text wrong): {count_2} times.
- Text improves image prediction (Text correct, image wrong): {count_1} times.
- Fusion resolves ambiguous cases (Synergy): {fusion_helps} times.
- Fusion hurts (Destructive interference): {fusion_hurts} times.
"""

    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(summary_md)
        
    df_results.to_csv(out_csv, index=False)
    
    return summary_md
