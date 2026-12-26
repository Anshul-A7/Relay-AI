Feature: Camera and framing

  Scenario: AC-001
    Given the camera and framing work is in place
    When it is verified
    Then denied, missing and lost camera states are recoverable and stop releases all tracks

  Scenario: AC-002
    Given the camera and framing work is in place
    When it is verified
    Then framing feedback identifies missing hands and several people
