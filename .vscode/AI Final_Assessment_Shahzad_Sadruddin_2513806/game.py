from ast import If
import pygame
import random
from enum import Enum
from collections import namedtuple
import numpy as np
import os

class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4

Point = namedtuple('Point', 'x, y')

# rgb colors
WHITE = (255, 255, 255)
RED = (200,0,0)
BLUE1 = (0, 0, 255)
BLUE2 = (0, 100, 255)
BLACK = (0,0,0)
PINK = (255, 192, 203)
GREEN = (0,255,0)
YELLOW = (255, 255, 0)

BLOCK_SIZE = 20
SPEED = 20000  # Very fast for training

class SnakeGameAI:

    def __init__(self, w=640, h=480):
        self.w = w
        self.h = h

        # Initialize pygame completely first
        pygame.init()
        pygame.font.init()

        # init display
        self.display = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption('Snake AI Training')
        self.clock = pygame.time.Clock()

        # Initialize font after everything else is set up
        self.font = pygame.font.SysFont('arial', 25)

        # Load images
        self.load_images()

        self.reset()

    def load_images(self):
        """Load snake and food images"""
        try:
            # Try to load images from the directory
            script_dir = os.path.dirname(os.path.abspath(__file__))
            snake_img_path = os.path.join(script_dir, 'Cobra_Snake.png')
            apple_img_path = os.path.join(script_dir, 'Apple_Food.jpg')
            
            if os.path.exists(snake_img_path):
                self.snake_img = pygame.image.load(snake_img_path)
                self.snake_img = pygame.transform.scale(self.snake_img, (BLOCK_SIZE, BLOCK_SIZE))
                self.use_snake_img = True
                print(f"Loaded snake image from {snake_img_path}")
            else:
                self.use_snake_img = False
                print(f"Snake image not found at {snake_img_path}, using default rendering")
            
            if os.path.exists(apple_img_path):
                self.apple_img = pygame.image.load(apple_img_path)
                self.apple_img = pygame.transform.scale(self.apple_img, (BLOCK_SIZE, BLOCK_SIZE))
                self.use_apple_img = True
                print(f"Loaded apple image from {apple_img_path}")
            else:
                self.use_apple_img = False
                print(f"Apple image not found at {apple_img_path}, using default rendering")
                
        except Exception as e:
            print(f"Error loading images: {e}")
            self.use_snake_img = False
            self.use_apple_img = False

    def reset(self):
        # init game state
        self.direction = Direction.RIGHT

        self.head = Point(self.w/2, self.h/2)
        self.snake = [self.head]  # Start with only the head

        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0


    def _place_food(self):
        x = random.randint(0, (self.w-BLOCK_SIZE )//BLOCK_SIZE )*BLOCK_SIZE
        y = random.randint(0, (self.h-BLOCK_SIZE )//BLOCK_SIZE )*BLOCK_SIZE
        self.food = Point(x, y)
        if self.food in self.snake:
            self._place_food()


    def play_step(self, action):
        self.frame_iteration += 1
        # 1. collect user input
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pass  # Ignore quit during training to avoid threading issues
        
        # 2. move
        self._move(action) # update the head
        self.snake.insert(0, self.head)
        
        # 3. check if game over
        reward = 0
        game_over = False
        if self.is_collision() or self.frame_iteration > 100*len(self.snake):
            game_over = True
            reward = -10
            return reward, game_over, self.score

        # 4. place new food or just move
        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food()
            # Don't pop - let snake grow by keeping the tail
        else:
            self.snake.pop()  # Remove tail when not eating (maintain length)
        
        # 5. update ui and clock
        self._update_ui()
        self.clock.tick(SPEED)
        # 6. return game over and score
        return reward, game_over, self.score


    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        # hits boundary
        if pt.x > self.w - BLOCK_SIZE or pt.x < 0 or pt.y > self.h - BLOCK_SIZE or pt.y < 0:
            return True
        # hits itself
        if pt in self.snake[1:]:
            return True

        return False


    def _update_ui(self):
        self.display.fill(BLACK)
        
        # Draw snake with images or default
        # Smaller segment size (centered in the grid space)
        segment_size = 16
        offset = (BLOCK_SIZE - segment_size) // 2  # Center the smaller segment
        
        for idx, pt in enumerate(self.snake):
            # Only use cobra image for the head (first segment)
            if idx == 0 and self.use_snake_img:
                # Use cobra image for head only
                self.display.blit(self.snake_img, pygame.Rect(pt.x + offset, pt.y + offset, segment_size, segment_size))
            elif idx == len(self.snake) - 1:
                # Last segment is always RED (tail)
                pygame.draw.rect(self.display, RED, pygame.Rect(pt.x + offset, pt.y + offset, segment_size, segment_size))
            else:
                # Body segments follow pattern: 3 blue, 1 pink, 1 green, repeat
                # idx-1 because head is index 0, body starts at index 1
                body_idx = idx - 1
                pattern_position = body_idx % 6
                  # 6-segment pattern

                if pattern_position < 3:
                    # First 3 segments in pattern: BLUE
                    color1 = BLUE1
                    color2 = BLUE2
                elif pattern_position == 3:
                    # 4th segment in pattern: PINK
                    color1 = PINK
                    color2 = PINK
                elif pattern_position == 4:
                    # 5th segment in pattern: GREEN
                    color1 = GREEN
                    color2 = GREEN
                else:
                    color1 = YELLOW
                    color2 = YELLOW

                # Draw the segment with uniform smaller size (same size for all colors)
                pygame.draw.rect(self.display, color1, pygame.Rect(pt.x + offset, pt.y + offset, segment_size, segment_size))
        # Draw food with image or default
        if self.use_apple_img:
            self.display.blit(self.apple_img, pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE))
        else:
            pygame.draw.rect(self.display, RED, pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE))

        # Ensure font is initialized before rendering
        if not hasattr(self, 'font') or self.font is None:
            if not pygame.font.get_init():
                pygame.font.init()
            self.font = pygame.font.SysFont('arial', 25)
        
        text = self.font.render("Score: " + str(self.score), True, WHITE)
        self.display.blit(text, [0, 0])
        pygame.display.flip()


    def _move(self, action):
        # [straight, right, left]

        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)

        if np.array_equal(action, [1, 0, 0]):
            new_dir = clock_wise[idx] # no change
        elif np.array_equal(action, [0, 1, 0]):
            next_idx = (idx + 1) % 4
            new_dir = clock_wise[next_idx] # right turn r -> d -> l -> u
        else: # [0, 0, 1]
            next_idx = (idx - 1) % 4
            new_dir = clock_wise[next_idx] # left turn r -> u -> l -> d

        self.direction = new_dir

        x = self.head.x
        y = self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE

        self.head = Point(x, y)
