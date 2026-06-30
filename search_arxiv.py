import arxiv, sys, json
queries = sys.argv[1:]
client = arxiv.Client(page_size=15, delay_seconds=3, num_retries=3)
seen=set()
for q in queries:
    print(f"\n===== QUERY: {q} =====")
    search = arxiv.Search(query=q, max_results=12, sort_by=arxiv.SortCriterion.Relevance)
    try:
        for r in client.results(search):
            aid = r.entry_id.split('/abs/')[-1]
            if aid in seen: continue
            seen.add(aid)
            print(f"[{aid}] {r.title} ({r.published.year})")
            print(f"   {r.summary[:280].replace(chr(10),' ')}...")
    except Exception as e:
        print("ERR", e)
