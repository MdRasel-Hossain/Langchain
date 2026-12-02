student_answer = """
Machine learning is a branch of artificial intelligence.
It allows computers to learn patterns from data.
It is commonly used for predictions and classification.
"""

#step 1 : clean the answer 
def clean_answer(answer):
    return answer.strip()


cleaned_answer = clean_answer(student_answer)

#step 2 : count the words 

def count_words(answer): 
    return len(answer.split())

word_count = count_words(cleaned_answer)



#step 3 : generate feedback 

def generate_feedback(answer,word_count): 
    return f"""
    The answer contains {word_count} words.
    The student provided the following explanation:
    {answer}

      """

feedback = generate_feedback(cleaned_answer,word_count)


#step 4 : format the feedback 

def format_feedback(feedback): 
    return feedback.strip().upper()

final_feedback = format_feedback(feedback)

print(final_feedback)