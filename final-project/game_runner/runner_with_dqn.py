import pygame
import sys
import time
import os

from minesweeper import Minesweeper, MinesweeperAI
from dqn_agent_pygame import DQNAgentPygame
from hybrid_agent_pygame import HybridAgentPygame

# Game configuration
HEIGHT = 9
WIDTH = 9
MINES = 10

# Colors
BLACK = (0, 0, 0)
GRAY = (180, 180, 180)
WHITE = (255, 255, 255)
GREEN = (0, 150, 0)
BLUE = (0, 0, 255)
RED = (255, 0, 0)
PURPLE = (128, 0, 128)  # New color for hybrid agent

# Create game
pygame.init()
size = width, height = 900, 500  # Made even wider to accommodate hybrid button
screen = pygame.display.set_mode(size)
pygame.display.set_caption("Minesweeper - Logic AI vs DQN vs Hybrid Agent")

# Fonts
OPEN_SANS = "assets/fonts/OpenSans-Regular.ttf"
smallFont = pygame.font.Font(OPEN_SANS, 16)
mediumFont = pygame.font.Font(OPEN_SANS, 20)
largeFont = pygame.font.Font(OPEN_SANS, 32)

# Compute board size
BOARD_PADDING = 20
board_width = ((2 / 3) * width) - (BOARD_PADDING * 2)
board_height = height - (BOARD_PADDING * 2)
cell_size = int(min(board_width / WIDTH, board_height / HEIGHT))
board_origin = (BOARD_PADDING, BOARD_PADDING)

# Add images
flag = pygame.image.load("assets/images/flag.png")
flag = pygame.transform.scale(flag, (cell_size, cell_size))
mine = pygame.image.load("assets/images/mine.png")
mine = pygame.transform.scale(mine, (cell_size, cell_size))

# Create game and AI agents
game = Minesweeper(height=HEIGHT, width=WIDTH, mines=MINES)
logic_ai = MinesweeperAI(height=HEIGHT, width=WIDTH)
dqn_ai = DQNAgentPygame(height=HEIGHT, width=WIDTH, mines=MINES)
hybrid_ai = HybridAgentPygame(height=HEIGHT, width=WIDTH, mines=MINES)

# Game state
revealed = set()
flags = set()
lost = False
won = False
current_ai = "none"  # "logic", "dqn", "hybrid", or "none"
auto_play = False
auto_play_delay = 0.3

# Show instructions initially
instructions = True

def reset_game():
    """Reset all game state"""
    global game, logic_ai, dqn_ai, hybrid_ai, revealed, flags, lost, won, current_ai, auto_play
    game = Minesweeper(height=HEIGHT, width=WIDTH, mines=MINES)
    logic_ai = MinesweeperAI(height=HEIGHT, width=WIDTH)
    dqn_ai.reset()
    hybrid_ai.reset()
    revealed = set()
    flags = set()
    lost = False
    won = False
    current_ai = "none"
    auto_play = False

def sync_ai_mines_to_flags():
    """Sync mines discovered by Logic AI to visual flags"""
    global flags
    
    # Add any newly discovered mines to flags (only for logic AI and hybrid AI)
    if current_ai == "logic":
        new_mines = logic_ai.mines - flags
        if new_mines:
            flags.update(new_mines)
            for mine in new_mines:
                print(f"🚩 Logic AI flagged mine at {mine}")
            check_win_condition()  # Check win after auto-flagging
    elif current_ai == "hybrid" and hybrid_ai.logic_ai is not None:
        new_mines = hybrid_ai.logic_ai.mines - flags
        if new_mines:
            flags.update(new_mines)
            for mine in new_mines:
                print(f"🚩 Hybrid AI flagged mine at {mine}")
            check_win_condition()  # Check win after auto-flagging

def check_win_condition():
    """Check if the game is won"""
    global won
    
    # Win condition 1: All non-mine cells are revealed
    total_cells = HEIGHT * WIDTH
    mines_count = len(game.mines)
    revealed_count = len(revealed)
    all_safe_revealed = revealed_count == total_cells - mines_count
    
    # Win condition 2: All mines are correctly flagged
    all_mines_flagged = flags == game.mines
    
    # Debug information
    print(f"🔍 Win check: {revealed_count}/{total_cells - mines_count} safe cells revealed, {len(flags)}/{mines_count} mines flagged")
    
    # Win if either condition is met
    if all_safe_revealed or all_mines_flagged:
        won = True
        if all_safe_revealed and all_mines_flagged:
            print("🎉 Perfect win! All safe cells revealed AND all mines flagged!")
        elif all_safe_revealed:
            print("✅ Win by revealing all safe cells!")
        elif all_mines_flagged:
            print("🚩 Win by flagging all mines correctly!")
        return True
    
    return False

def make_ai_move(ai_type):
    """Make a move using the specified AI"""
    global current_ai
    
    if ai_type == "logic":
        move = logic_ai.make_safe_move()
        if move is None:
            move = logic_ai.make_random_move()
            if move is None:
                return None
            else:
                print("Logic AI making random move")
        else:
            print("Logic AI making safe move")
    
    elif ai_type == "dqn":
        move = dqn_ai.get_action(game, revealed, flags)
        if move is None:
            return None
        print(f"DQN AI making move: {move}")
    
    elif ai_type == "hybrid":
        move = hybrid_ai.get_action(game, revealed, flags)
        if move is None:
            return None
        # Get statistics for debugging
        stats = hybrid_ai.get_stats()
        print(f"Hybrid AI making move: {move} (Logic: {stats['logic_moves']}, DQN: {stats['dqn_moves']})")
    
    else:
        return None
    
    current_ai = ai_type
    return move

# Main game loop
clock = pygame.time.Clock()
last_auto_move_time = 0

while True:
    current_time = time.time()
    
    # Check if game quit
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            sys.exit()
        
        # Handle key presses
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                auto_play = not auto_play
                print(f"Auto-play: {'ON' if auto_play else 'OFF'}")
            elif event.key == pygame.K_r:
                reset_game()
                print("Game reset")

    screen.fill(BLACK)

    # Show game instructions
    if instructions:
        # Title
        title = largeFont.render("Minesweeper: Logic vs DQN vs Hybrid", True, WHITE)
        titleRect = title.get_rect()
        titleRect.center = ((width / 2), 50)
        screen.blit(title, titleRect)

        # Rules
        rules = [
            "Click a cell to reveal it manually",
            "Right-click to flag potential mines",
            "Win by revealing all safe cells OR flagging all mines!",
            "Use AI buttons to see different agents play",
            "🧠 Hybrid AI combines Logic + DQN for best performance",
            "SPACE: Toggle auto-play mode",
            "R: Reset game"
        ]
        for i, rule in enumerate(rules):
            line = smallFont.render(rule, True, WHITE)
            lineRect = line.get_rect()
            lineRect.center = ((width / 2), 140 + 25 * i)
            screen.blit(line, lineRect)

        # Play game button
        buttonRect = pygame.Rect((width / 4), (3 / 4) * height, width / 2, 50)
        buttonText = mediumFont.render("Start Game", True, BLACK)
        buttonTextRect = buttonText.get_rect()
        buttonTextRect.center = buttonRect.center
        pygame.draw.rect(screen, WHITE, buttonRect)
        screen.blit(buttonText, buttonTextRect)

        # Check if play button clicked
        click, _, _ = pygame.mouse.get_pressed()
        if click == 1:
            mouse = pygame.mouse.get_pos()
            if buttonRect.collidepoint(mouse):
                instructions = False
                time.sleep(0.3)

        pygame.display.flip()
        continue

    # Draw board
    cells = []
    for i in range(HEIGHT):
        row = []
        for j in range(WIDTH):
            # Draw rectangle for cell
            rect = pygame.Rect(
                board_origin[0] + j * cell_size,
                board_origin[1] + i * cell_size,
                cell_size, cell_size
            )
            pygame.draw.rect(screen, GRAY, rect)
            pygame.draw.rect(screen, WHITE, rect, 2)

            # Add a mine, flag, or number if needed
            if game.is_mine((i, j)) and lost:
                screen.blit(mine, rect)
            elif (i, j) in flags:
                screen.blit(flag, rect)
            elif (i, j) in revealed:
                neighbors = game.nearby_mines((i, j))
                if neighbors > 0:
                    # Color numbers differently
                    colors = [BLACK, BLUE, GREEN, RED, RED, RED, RED, RED, RED]
                    color = colors[min(neighbors, 8)]
                    number = smallFont.render(str(neighbors), True, color)
                    numberRect = number.get_rect()
                    numberRect.center = rect.center
                    screen.blit(number, numberRect)

            row.append(rect)
        cells.append(row)

    # Control panel area
    panel_x = (2 / 3) * width + BOARD_PADDING
    panel_width = (width / 3) - BOARD_PADDING * 2
    button_height = 35
    button_spacing = 10

    # Logic AI Move button
    logic_button = pygame.Rect(panel_x, 50, panel_width, button_height)
    logic_color = GREEN if current_ai == "logic" else WHITE
    pygame.draw.rect(screen, logic_color, logic_button)
    pygame.draw.rect(screen, BLACK, logic_button, 2)
    buttonText = smallFont.render("Logic AI Move", True, BLACK)
    buttonRect = buttonText.get_rect()
    buttonRect.center = logic_button.center
    screen.blit(buttonText, buttonRect)

    # DQN AI Move button
    dqn_button = pygame.Rect(panel_x, 50 + button_height + button_spacing, panel_width, button_height)
    dqn_color = BLUE if current_ai == "dqn" else WHITE
    pygame.draw.rect(screen, dqn_color, dqn_button)
    pygame.draw.rect(screen, BLACK, dqn_button, 2)
    buttonText = smallFont.render("DQN AI Move", True, BLACK)
    buttonRect = buttonText.get_rect()
    buttonRect.center = dqn_button.center
    screen.blit(buttonText, buttonRect)

    # Hybrid AI Move button
    hybrid_button = pygame.Rect(panel_x, 50 + 2 * (button_height + button_spacing), panel_width, button_height)
    hybrid_color = PURPLE if current_ai == "hybrid" else WHITE
    pygame.draw.rect(screen, hybrid_color, hybrid_button)
    pygame.draw.rect(screen, BLACK, hybrid_button, 2)
    buttonText = smallFont.render("Hybrid AI Move", True, BLACK)
    buttonRect = buttonText.get_rect()
    buttonRect.center = hybrid_button.center
    screen.blit(buttonText, buttonRect)

    # Auto-play button
    auto_button = pygame.Rect(panel_x, 50 + 3 * (button_height + button_spacing), panel_width, button_height)
    auto_color = GREEN if auto_play else WHITE
    pygame.draw.rect(screen, auto_color, auto_button)
    pygame.draw.rect(screen, BLACK, auto_button, 2)
    auto_text = "Auto-play: ON" if auto_play else "Auto-play: OFF"
    buttonText = smallFont.render(auto_text, True, BLACK)
    buttonRect = buttonText.get_rect()
    buttonRect.center = auto_button.center
    screen.blit(buttonText, buttonRect)

    # Reset button
    reset_button = pygame.Rect(panel_x, 50 + 4 * (button_height + button_spacing), panel_width, button_height)
    pygame.draw.rect(screen, WHITE, reset_button)
    pygame.draw.rect(screen, BLACK, reset_button, 2)
    buttonText = smallFont.render("Reset Game", True, BLACK)
    buttonRect = buttonText.get_rect()
    buttonRect.center = reset_button.center
    screen.blit(buttonText, buttonRect)

    # Game status
    status_y = 50 + 5 * (button_height + button_spacing) + 20
    if lost:
        status_text = "GAME LOST!"
        status_color = RED
    elif won:
        status_text = "GAME WON!"
        status_color = GREEN
    else:
        status_text = f"Cells left: {HEIGHT * WIDTH - len(revealed) - MINES}"
        status_color = WHITE
    
    status = mediumFont.render(status_text, True, status_color)
    statusRect = status.get_rect()
    statusRect.center = (panel_x + panel_width // 2, status_y)
    screen.blit(status, statusRect)

    # Current AI indicator
    ai_status_y = status_y + 40
    ai_text = f"Current AI: {current_ai.upper() if current_ai != 'none' else 'MANUAL'}"
    ai_status = smallFont.render(ai_text, True, WHITE)
    aiRect = ai_status.get_rect()
    aiRect.center = (panel_x + panel_width // 2, ai_status_y)
    screen.blit(ai_status, aiRect)

    # Hybrid AI statistics (if hybrid is being used)
    if current_ai == "hybrid":
        stats = hybrid_ai.get_stats()
        if stats['total_moves'] > 0:
            hybrid_stats_y = ai_status_y + 30
            stats_text = f"Logic: {stats['logic_ratio']:.1%}, DQN: {stats['dqn_ratio']:.1%}"
            stats_status = smallFont.render(stats_text, True, PURPLE)
            statsRect = stats_status.get_rect()
            statsRect.center = (panel_x + panel_width // 2, hybrid_stats_y)
            screen.blit(stats_status, statsRect)

    # Handle auto-play
    if auto_play and not lost and not won and current_ai != "none":
        if current_time - last_auto_move_time > auto_play_delay:
            move = make_ai_move(current_ai)
            if move:
                # Check if we should win before processing this move
                check_win_condition()
                
                # Only process the move if game hasn't been won yet
                if not won:
                    if game.is_mine(move):
                        lost = True
                        print(f"💥 Auto-play lost! Hit mine at {move}")
                    else:
                        nearby = game.nearby_mines(move)
                        revealed.add(move)
                        print(f"✅ Auto-play revealed {move}, neighbors: {nearby}")
                        if current_ai == "logic":
                            logic_ai.add_knowledge(move, nearby)
                        elif current_ai == "hybrid" and hybrid_ai.logic_ai is not None:
                            hybrid_ai.add_knowledge(move, nearby)
                        sync_ai_mines_to_flags()
                        check_win_condition()
                else:
                    print(f"🎉 Auto-play: Game already won! Ignoring move {move}")
                
            last_auto_move_time = current_time

    # Handle mouse input
    move = None
    left, _, right = pygame.mouse.get_pressed()

    # Check for a right-click to toggle flagging
    if right == 1 and not lost and not won:
        mouse = pygame.mouse.get_pos()
        for i in range(HEIGHT):
            for j in range(WIDTH):
                if cells[i][j].collidepoint(mouse) and (i, j) not in revealed:
                    if (i, j) in flags:
                        flags.remove((i, j))
                    else:
                        flags.add((i, j))
                    time.sleep(0.2)

    elif left == 1:
        mouse = pygame.mouse.get_pos()

        # Logic AI button
        if logic_button.collidepoint(mouse) and not lost and not won:
            move = make_ai_move("logic")
            time.sleep(0.2)

        # DQN AI button  
        elif dqn_button.collidepoint(mouse) and not lost and not won:
            move = make_ai_move("dqn")
            time.sleep(0.2)
        
        # Hybrid AI button
        elif hybrid_button.collidepoint(mouse) and not lost and not won:
            move = make_ai_move("hybrid")
            time.sleep(0.2)
        
        # Auto-play button
        elif auto_button.collidepoint(mouse):
            auto_play = not auto_play
            time.sleep(0.2)

        # Reset button
        elif reset_button.collidepoint(mouse):
            reset_game()
            time.sleep(0.2)

        # Manual cell click
        elif not lost and not won:
            for i in range(HEIGHT):
                for j in range(WIDTH):
                    if (cells[i][j].collidepoint(mouse)
                            and (i, j) not in flags
                            and (i, j) not in revealed):
                        move = (i, j)
                        current_ai = "none"  # Reset AI indicator for manual moves

    # Process move
    if move:
        # Check if we should win before processing this move
        check_win_condition()
        
        # Only process move if game hasn't been won yet
        if not won:
            if game.is_mine(move):
                lost = True
                print(f"💥 Game lost! Hit mine at {move}")
            else:
                nearby = game.nearby_mines(move)
                revealed.add(move)
                print(f"✅ Revealed {move}, neighbors: {nearby}")
                
                # Update AI knowledge if move was made by logic AI or hybrid AI
                if current_ai == "logic":
                    logic_ai.add_knowledge(move, nearby)
                elif current_ai == "hybrid" and hybrid_ai.logic_ai is not None:
                    hybrid_ai.add_knowledge(move, nearby)
                sync_ai_mines_to_flags()
                check_win_condition()
        else:
            print(f"🎉 Game already won! Ignoring move {move}")

    pygame.display.flip()
    clock.tick(60)  # 60 FPS