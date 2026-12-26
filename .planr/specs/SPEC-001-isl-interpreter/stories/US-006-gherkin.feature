Feature: Live recognition

  Scenario: AC-001
    Given the live recognition work is in place
    When it is verified
    Then sliding-window recognition emits each sign once

  Scenario: AC-002
    Given the live recognition work is in place
    When it is verified
    Then low-confidence input leads to clarification, never a final result

  Scenario: AC-003
    Given the live recognition work is in place
    When it is verified
    Then latency per stage is measured against plan targets
