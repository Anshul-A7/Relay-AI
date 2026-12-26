Feature: Perception

  Scenario: AC-001
    Given the perception work is in place
    When it is verified
    Then perception runs in a worker without queue growth

  Scenario: AC-002
    Given the perception work is in place
    When it is verified
    Then python and TypeScript features match within 1e-4 on shared fixtures
