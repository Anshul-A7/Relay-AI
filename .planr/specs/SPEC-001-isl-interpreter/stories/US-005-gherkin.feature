Feature: Baseline sign model

  Scenario: AC-001
    Given the baseline sign model work is in place
    When it is verified
    Then experiments follow plan section 7.7 and are reproducible from config

  Scenario: AC-002
    Given the baseline sign model work is in place
    When it is verified
    Then oNNX output matches PyTorch within 1e-3 on WASM and WebGPU
