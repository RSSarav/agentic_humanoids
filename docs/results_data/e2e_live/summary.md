| case | seed | instruction | plan | task status | step statuses | errors |
|---|---|---|---|---|---|---|
| direct_001 | 0 | Press the elevator button | press_button(button_1) | SUCCEEDED | SUCCEEDED | - |
| play_001 | 0 | Dance | play_motion(dance_in_da_party_001__A464) | SUCCEEDED | SUCCEEDED (dance_in_da_party_001__A464) | - |
| play_002 | 0 | Do a squat | play_motion(squat_001__A359) | SUCCEEDED | SUCCEEDED (squat_001__A359) | - |
| play_003 | 0 | Do a lunge | play_motion(forward_lunge_R_001__A359_M) | SUCCEEDED | SUCCEEDED (forward_lunge_R_001__A359_M) | - |
| play_005 | 0 | Do a kick | play_motion(neutral_kick_R_001__A543) | SUCCEEDED | SUCCEEDED (neutral_kick_R_001__A543) | - |
| play_009 | 0 | Dance and then do a squat | play_motion(dance_in_da_party_001__A464), play_motion(squat_001__A359) | SUCCEEDED | SUCCEEDED (dance_in_da_party_001__A464), SUCCEEDED (squat_001__A359) | - |
| play_010 | 0 | Press the button and then dance | press_button(button_1), play_motion(dance_in_da_party_001__A464) | SUCCEEDED | SUCCEEDED, SUCCEEDED (dance_in_da_party_001__A464) | - |
| amb_009 | 0 | Do some exercise | play_motion(squat_001__A359) | SUCCEEDED | SUCCEEDED (squat_001__A359) | - |
| play_infeas_001 | 0 | Do the moonwalk | - | TASK_FAILED | - | UNKNOWN_SKILL |
