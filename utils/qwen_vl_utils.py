def process_vision_info(messages):
    image_paths = []
    for message in messages:
        if message.get('role') == 'user':
            for content_item in message.get('content', []):
                if content_item.get('type') == 'image':
                    image_paths.append(content_item.get('image'))
    return [path for path in image_paths if path is not None]