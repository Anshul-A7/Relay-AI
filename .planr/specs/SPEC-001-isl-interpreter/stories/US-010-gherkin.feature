Feature: Speech to text

  Scenario: AC-001
    Given the speech to text work is in place
    When it is verified
    Then microphone use is explicit, visible and stoppable, and remote processing needs consent
