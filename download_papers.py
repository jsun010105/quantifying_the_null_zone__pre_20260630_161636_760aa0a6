import urllib.request, os, time
papers = {
 "2502.17424_emergent_misalignment_narrow_finetuning": "https://arxiv.org/pdf/2502.17424",
 "2310.03693_finetuning_compromises_safety_qi": "https://arxiv.org/pdf/2310.03693",
 "2406.05946_safety_alignment_few_tokens_deep": "https://arxiv.org/pdf/2406.05946",
 "2506.05346_why_guardrails_collapse_similarity_analysis": "https://arxiv.org/pdf/2506.05346",
 "2602.15799_geometry_alignment_collapse": "https://arxiv.org/pdf/2602.15799",
 "2507.03662_re_emergent_misalignment": "https://arxiv.org/pdf/2507.03662",
 "2602.07852_em_easy_narrow_hard": "https://arxiv.org/pdf/2602.07852",
 "2506.11618_convergent_linear_representations_em": "https://arxiv.org/pdf/2506.11618",
 "2408.02946_scaling_trends_data_poisoning": "https://arxiv.org/pdf/2408.02946",
 "2410.15821_effect_finetuning_toxicity": "https://arxiv.org/pdf/2410.15821",
 "2409.18169_harmful_finetuning_survey": "https://arxiv.org/pdf/2409.18169",
 "2408.09600_antidote_post_finetuning_defense": "https://arxiv.org/pdf/2408.09600",
 "2605.26526_openweight_defenses_simple_attacks": "https://arxiv.org/pdf/2605.26526",
 "2402.04177_scaling_laws_downstream_task": "https://arxiv.org/pdf/2402.04177",
}
os.makedirs("papers", exist_ok=True)
hdr={'User-Agent':'Mozilla/5.0 research'}
for name,url in papers.items():
    path=f"papers/{name}.pdf"
    if os.path.exists(path) and os.path.getsize(path)>10000:
        print("skip",name); continue
    try:
        req=urllib.request.Request(url,headers=hdr)
        d=urllib.request.urlopen(req,timeout=60).read()
        open(path,'wb').write(d)
        print(f"OK {name} {len(d)//1024}KB")
    except Exception as e:
        print(f"FAIL {name}: {e}")
    time.sleep(2)
