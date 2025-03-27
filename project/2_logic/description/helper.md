Helper Functions for the rest of the Project 

For the remaining questions, we will rely on the following helper functions, which will be referenced by the pseudocode for localization, mapping, and SLAM.
Add pacphysics, action, and percept information to KB
Add to KB: pacphysics_axioms(...), which you wrote in q3. Use sensorAxioms and allLegalSuccessorAxioms for localization and mapping, and SLAMSensorAxioms and SLAMSuccessorAxioms for SLAM only.
Add to KB: Pacman takes action prescribed by agent.actions[t]
Get the percepts by calling agent.getPercepts() and pass the percepts to fourBitPerceptRules(...) for localization and mapping, or numAdjWallsPerceptRules(...) for SLAM. Add the resulting percept_rules to KB.
Find possible pacman locations with updated KB
possible_locations = []
Iterate over non_outer_wall_coords.
Can we prove whether Pacman is at (x, y)? Can we prove whether Pacman is not at (x, y)? Use entails and the KB.
If there exists a satisfying assignment where Pacman is at (x, y) at time t, add (x, y) to possible_locations.
Add to KB: (x, y) locations where Pacman is provably at, at time t.
Add to KB: (x, y) locations where Pacman is provably not at, at time t.
Hint: check if the results of entails contradict each other (i.e. KB entails A and entails ¬ A). If they do, print feedback to help debugging.
Find provable wall locations with updated KB
Iterate over non_outer_wall_coords.
Can we prove whether a wall is at (x, y)? Can we prove whether a wall is not at (x, y)? Use entails and the KB.
Add to KB and update known_map: (x, y) locations where there is provably a wall.
Add to KB and update known_map: (x, y) locations where there is provably not a wall.
Hint: check if the results of entails contradict each other (i.e. KB entails A and entails ¬ A). If they do, print feedback to help debugging.
Observation: we add known Pacman locations and walls to KB so that we don't have to redo the work of finding this on later timesteps; this is technically redundant information since we proved it using the KB in the first place.

