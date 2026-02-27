import math

# Initialize board
def initialize_board():
    return [' ' for _ in range(9)]

# Print board
def print_board(board):
    for i in range(3):
        row = board[i*3:(i+1)*3]
        print('| ' + ' | '.join(row) + ' |')
    print()

# Check winner
def check_winner(board, player):
    win_conditions = [
        [0,1,2], [3,4,5], [6,7,8],
        [0,3,6], [1,4,7], [2,5,8],
        [0,4,8], [2,4,6]
    ]
    for condition in win_conditions:
        if board[condition[0]] == board[condition[1]] == board[condition[2]] == player:
            return True
    return False

# Check draw
def is_full(board):
    return ' ' not in board

# Evaluate board
def evaluate(board):
    if check_winner(board, 'O'):
        return 1
    elif check_winner(board, 'X'):
        return -1
    else:
        return 0

# Minimax
def minimax(board, depth, is_maximizing):

    score = evaluate(board)

    if score == 1:
        return score - depth

    if score == -1:
        return score + depth

    if is_full(board):
        return 0

    if is_maximizing:

        best_score = -math.inf

        for i in range(9):
            if board[i] == ' ':
                board[i] = 'O'
                score = minimax(board, depth+1, False)
                board[i] = ' '
                best_score = max(score, best_score)

        return best_score

    else:

        best_score = math.inf

        for i in range(9):
            if board[i] == ' ':
                board[i] = 'X'
                score = minimax(board, depth+1, True)
                board[i] = ' '
                best_score = min(score, best_score)

        return best_score


# Get best move
def get_best_move(board):

    best_score = -math.inf
    best_move = None

    for i in range(9):

        if board[i] == ' ':

            board[i] = 'O'
            score = minimax(board, 0, False)
            board[i] = ' '

            if score > best_score:
                best_score = score
                best_move = i

    return best_move


# Player move
def player_move(board):

    while True:

        move = int(input("Enter position (1-9): ")) - 1

        if 0 <= move <= 8 and board[move] == ' ':
            board[move] = 'X'
            break
        else:
            print("Invalid move, try again")


# Game loop
def play_game():

    board = initialize_board()

    print("You = X, AI = O")
    print_board(board)

    while True:

        player_move(board)
        print_board(board)

        if check_winner(board, 'X'):
            print("You win!")
            break

        if is_full(board):
            print("Draw!")
            break

        print("AI move...")

        ai_move = get_best_move(board)
        board[ai_move] = 'O'

        print_board(board)

        if check_winner(board, 'O'):
            print("AI wins!")
            break

        if is_full(board):
            print("Draw!")
            break


# Run
play_game()