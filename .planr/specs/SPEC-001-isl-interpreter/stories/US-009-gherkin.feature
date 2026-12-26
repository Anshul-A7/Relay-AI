Feature: Windows desktop

  Scenario: AC-001
    Given the windows desktop work is in place
    When it is verified
    Then a clean machine installs, uses the camera, speaks and uninstalls
