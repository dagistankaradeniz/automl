import { type Location } from 'react-router-dom'
import { useLocation, useNavigate } from 'react-router-dom'

export function useBackgroundNavigate() {
  const location = useLocation()
  const navigate = useNavigate()
  return (to: string) => {
    const bg = (location.state as { backgroundLocation?: Location })?.backgroundLocation
    if (bg) {
      // Already inside a modal — replace current entry so navigate(-1) lands on main page
      navigate(to, { replace: true, state: { backgroundLocation: bg } })
    } else {
      // First navigation from main page — push so navigate(-1) returns to /
      navigate(to, { state: { backgroundLocation: location } })
    }
  }
}
