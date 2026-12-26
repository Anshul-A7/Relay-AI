Feature: Foundation and contracts

  Scenario: AC-001
    Given the foundation and contracts work is in place
    When it is verified
    Then a static web build succeeds and CI runs typecheck and tests

  Scenario: AC-002
    Given the foundation and contracts work is in place
    When it is verified
    Then contract schemas reject invalid payloads and are versioned
