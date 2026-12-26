Feature: Phrases and sentences (L2, L3)

  Scenario: AC-001
    Given the phrases and sentences (l2, l3) work is in place
    When it is verified
    Then sign error rate on unseen-signer phrases meets the L2 gate

  Scenario: AC-002
    Given the phrases and sentences (l2, l3) work is in place
    When it is verified
    Then every content word in output traces to a recognised token
