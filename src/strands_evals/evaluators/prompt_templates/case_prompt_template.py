from ...types.evaluation import EvaluationData, InputT, OutputT


def compose_test_prompt(
    evaluation_case: EvaluationData[InputT, OutputT],
    rubric: str,
    include_inputs: bool,
    uses_trajectory: bool = False,
    trajectory_description: dict | None = None,
    uses_environment_state: bool = False,
    trajectory_override: str | None = None,
) -> str:
    """
    Compose the prompt for a test case evaluation.

    Args:
        evaluation_case: The evaluation data containing input, output, and trajectory information
        rubric: The evaluation criteria to be applied
        include_inputs: Whether to include the input in the prompt
        uses_trajectory: Whether this is a trajectory-based evaluation
        trajectory_description: A dictionary describing the type of trajectory expected for this evaluation.
        uses_environment_state: Whether this is an environment-state-based evaluation
        trajectory_override: When set (and uses_trajectory), the string placed inside
            <Trajectory> instead of the full actual_trajectory — used to substitute a
            compact trace overview when the trajectory would overflow the judge.

    Returns:
        str: The formatted evaluation prompt

    Raises:
        Exception: If actual_output is missing for output-only evaluations
        Exception: If actual_trajectory is missing for trajectory evaluations
        Exception: If actual_environment_state is missing for environment state evaluations
    """
    evaluation_prompt = "Evaluate this singular test case. THE FINAL SCORE MUST BE A DECIMAL BETWEEN 0.0 AND 1.0 (NOT 0 to 10 OR 0 to 100). \n"
    if include_inputs:
        evaluation_prompt += f"<Input>{evaluation_case.input}</Input>\n"

    if uses_trajectory or uses_environment_state:  # these evaluations don't require actual_output
        if evaluation_case.actual_output is not None:
            evaluation_prompt += f"<Output>{evaluation_case.actual_output}</Output>\n"
    else:
        if evaluation_case.actual_output is None:
            raise Exception(
                "Please make sure the task function return the output or a dictionary with the key 'output'."
            )
        evaluation_prompt += f"<Output>{evaluation_case.actual_output}</Output>\n"

    if evaluation_case.expected_output is not None:
        evaluation_prompt += f"<ExpectedOutput>{evaluation_case.expected_output}</ExpectedOutput>\n"

    if uses_trajectory:  # trajectory evaluations require actual_trajectory
        if evaluation_case.actual_trajectory is None:
            raise Exception("Please make sure the task function return a dictionary with the key 'trajectory'.")
        trajectory_body = trajectory_override if trajectory_override is not None else evaluation_case.actual_trajectory
        evaluation_prompt += f"<Trajectory>{trajectory_body}</Trajectory>\n"

        if evaluation_case.expected_trajectory:
            evaluation_prompt += f"<ExpectedTrajectory>{evaluation_case.expected_trajectory}</ExpectedTrajectory>\n"

        if trajectory_description:
            evaluation_prompt += f"<TrajectoryDescription>{trajectory_description}</TrajectoryDescription>\n"

    if uses_environment_state:
        if evaluation_case.actual_environment_state is None:
            raise Exception("Please make sure the task function return a dictionary with the key 'environment_state'.")
        evaluation_prompt += (
            f"<ActualEnvironmentState>{evaluation_case.actual_environment_state}</ActualEnvironmentState>\n"
        )

        if evaluation_case.expected_environment_state:
            evaluation_prompt += (
                f"<ExpectedEnvironmentState>{evaluation_case.expected_environment_state}</ExpectedEnvironmentState>\n"
            )

    evaluation_prompt += f"<Rubric>{rubric}</Rubric>"

    return evaluation_prompt
