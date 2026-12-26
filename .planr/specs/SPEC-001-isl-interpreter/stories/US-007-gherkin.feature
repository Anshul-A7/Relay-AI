Feature: Speech and workspace (L1 release)

  Scenario: AC-001
    Given the speech and workspace (l1 release) work is in place
    When it is verified
    Then only final or typed text is spoken and can be stopped immediately

  Scenario: AC-002
    Given the speech and workspace (l1 release) work is in place
    When it is verified
    Then phrase board works offline without a camera

  Scenario: AC-003
    Given the speech and workspace (l1 release) work is in place
    When it is verified
    Then no off-origin request occurs during a session
