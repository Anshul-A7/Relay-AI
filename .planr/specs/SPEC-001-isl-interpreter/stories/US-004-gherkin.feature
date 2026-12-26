Feature: Data and evaluation

  Scenario: AC-001
    Given the data and evaluation work is in place
    When it is verified
    Then every dataset used has a complete rights-register row

  Scenario: AC-002
    Given the data and evaluation work is in place
    When it is verified
    Then splits are disjoint by source video and signer, or the limitation is recorded

  Scenario: AC-003
    Given the data and evaluation work is in place
    When it is verified
    Then the evaluation harness reports top-k, macro-F1, calibration and risk-coverage with confidence intervals
