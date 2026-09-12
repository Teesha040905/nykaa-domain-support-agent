from resilience.checkpoint import demonstrate_checkpoint_resume


def test_execution_pauses_before_interrupt_nodes():
    evidence = demonstrate_checkpoint_resume()
    before = evidence["steps"][0]
    assert before["node_log_so_far"] == ["input_guard", "intent_router"]
    assert before["execution_counts"] == {"input_guard": 1, "intent_router": 1}


def test_checkpoint_persisted_before_resume():
    evidence = demonstrate_checkpoint_resume()
    checkpoint_step = evidence["steps"][1]
    assert checkpoint_step["checkpoint_exists"] is True


def test_resume_completes_graph_without_reexecuting_prior_nodes():
    evidence = demonstrate_checkpoint_resume()
    after = evidence["steps"][2]
    assert after["node_log_final"][0:2] == ["input_guard", "intent_router"]
    assert "structured_response" in after["node_log_final"]
    assert evidence["nodes_not_re_executed"] == ["input_guard", "intent_router"]
    # downstream nodes should have been newly executed exactly once
    assert evidence["counts_after_resume"]["rag_node"] == 1
    assert evidence["counts_after_resume"]["structured_response"] == 1


def test_counts_unchanged_across_resume_for_completed_nodes():
    evidence = demonstrate_checkpoint_resume()
    before = evidence["counts_before_resume"]
    after = evidence["counts_after_resume"]
    for node in ("input_guard", "intent_router"):
        assert before[node] == after[node]
